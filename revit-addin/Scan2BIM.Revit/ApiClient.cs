using System;
using System.Collections.Generic;
using System.IO;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;

namespace Scan2BIM.Revit
{
    public sealed class Settings
    {
        public string ServerUrl { get; set; } = "http://localhost:8800";
        public string Token { get; set; } = "";

        static string PathOnDisk => System.IO.Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "Scan2BIM", "settings.json");

        public static Settings Load()
        {
            try
            {
                if (File.Exists(PathOnDisk))
                    return JsonSerializer.Deserialize<Settings>(File.ReadAllText(PathOnDisk)) ?? new Settings();
            }
            catch (Exception) { /* corrupt settings: fall back to defaults */ }
            return new Settings();
        }

        public void Save()
        {
            Directory.CreateDirectory(System.IO.Path.GetDirectoryName(PathOnDisk)!);
            File.WriteAllText(PathOnDisk, JsonSerializer.Serialize(this, new JsonSerializerOptions { WriteIndented = true }));
        }
    }

    public sealed class RemoteJob
    {
        public string JobId { get; set; } = "";
        public string Project { get; set; } = "";
        public string Status { get; set; } = "";
        public double Created { get; set; }
        public int Elements { get; set; }
        public string Sha256 { get; set; } = "";
        public override string ToString() =>
            $"{Project}  [{JobId[..Math.Min(8, JobId.Length)]}]  {Status}  {Elements} elements  " +
            DateTimeOffset.FromUnixTimeSeconds((long)Created).LocalDateTime.ToString("g");
    }

    /// <summary>Talks to the Scan2BIM web API. Calls run synchronously from the Revit API thread,
    /// with a timeout, so no Revit API object is touched off the main thread.</summary>
    public sealed class ApiClient
    {
        readonly HttpClient _http;
        readonly string _base;

        public ApiClient(Settings s)
        {
            _base = s.ServerUrl.TrimEnd('/');
            _http = new HttpClient { Timeout = TimeSpan.FromMinutes(10) };
            if (!string.IsNullOrWhiteSpace(s.Token))
                _http.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", s.Token);
        }

        string Get(string path) => Task.Run(async () =>
        {
            using var r = await _http.GetAsync(_base + path).ConfigureAwait(false);
            var body = await r.Content.ReadAsStringAsync().ConfigureAwait(false);
            if (!r.IsSuccessStatusCode) throw new InvalidOperationException($"GET {path}: {(int)r.StatusCode} {body}");
            return body;
        }).GetAwaiter().GetResult();

        public List<RemoteJob> ListJobs()
        {
            var list = new List<RemoteJob>();
            using var doc = JsonDocument.Parse(Get("/api/revit/jobs"));
            foreach (var j in doc.RootElement.EnumerateArray())
            {
                var man = j.GetProperty("manifest");
                list.Add(new RemoteJob
                {
                    JobId = j.GetProperty("job_id").GetString() ?? "",
                    Project = j.GetProperty("project").GetString() ?? "",
                    Status = j.GetProperty("status").GetString() ?? "",
                    Created = j.GetProperty("created").GetDouble(),
                    Elements = man.TryGetProperty("elements", out var e) ? e.GetInt32() : 0,
                    Sha256 = man.TryGetProperty("sha256", out var h) ? h.GetString() ?? "" : "",
                });
            }
            return list;
        }

        public ExchangeModel DownloadModel(RemoteJob job)
        {
            var json = Get($"/api/jobs/{job.JobId}/revit/model");
            using (var sha = System.Security.Cryptography.SHA256.Create())
            {
                var digest = Convert.ToHexString(sha.ComputeHash(Encoding.UTF8.GetBytes(json))).ToLowerInvariant();
                if (!string.IsNullOrEmpty(job.Sha256) && digest != job.Sha256)
                    throw new InvalidDataException("downloaded exchange file does not match the job manifest checksum");
            }
            var m = ExchangeModel.Parse(json);
            m.JobId = job.JobId;
            return m;
        }

        public void PostReport(string jobId, object report)
        {
            var content = new StringContent(JsonSerializer.Serialize(report), Encoding.UTF8, "application/json");
            Task.Run(async () =>
            {
                using var r = await _http.PostAsync($"{_base}/api/jobs/{jobId}/revit/report", content).ConfigureAwait(false);
                r.EnsureSuccessStatusCode();
            }).GetAwaiter().GetResult();
        }
    }
}

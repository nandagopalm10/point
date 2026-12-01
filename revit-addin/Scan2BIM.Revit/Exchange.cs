using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text.Json;

namespace Scan2BIM.Revit
{
    /// <summary>Typed view of scan2bim.revit/1 (model.revit.json). Geometry stays a JsonElement
    /// because its shape depends on the element kind.</summary>
    public sealed class ExchangeLevel
    {
        public string Id { get; set; } = "";
        public string Name { get; set; } = "";
        public double Elevation { get; set; }
        public double Height { get; set; }
    }

    public sealed class ExchangeElement
    {
        public string Id { get; set; } = "";
        public string Category { get; set; } = "";
        public string Method { get; set; } = "";
        public string? LevelId { get; set; }
        public string Name { get; set; } = "";
        public string Status { get; set; } = "";
        public double Confidence { get; set; }
        public string? Material { get; set; }
        public JsonElement Geometry { get; set; }
        public JsonElement Properties { get; set; }
        public JsonElement Relations { get; set; }
        public JsonElement Quality { get; set; }

        public double G(string key, double fallback = 0) =>
            Geometry.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : fallback;

        public double[]? Vec(string key) =>
            Geometry.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Array
                ? v.EnumerateArray().Select(x => x.GetDouble()).ToArray() : null;

        public List<double[]> Points(string key)
        {
            var list = new List<double[]>();
            if (Geometry.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Array)
                foreach (var p in v.EnumerateArray())
                    list.Add(p.EnumerateArray().Select(x => x.GetDouble()).ToArray());
            return list;
        }

        public string? S(string key) =>
            Geometry.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

        public string? Prop(string key) =>
            Properties.ValueKind == JsonValueKind.Object && Properties.TryGetProperty(key, out var v)
                ? v.ToString() : null;

        public double? QualityNum(string key) =>
            Quality.ValueKind == JsonValueKind.Object && Quality.TryGetProperty(key, out var v) &&
            v.ValueKind == JsonValueKind.Number ? v.GetDouble() : null;
    }

    public sealed class ExchangeModel
    {
        public string Schema { get; set; } = "";
        public string ProjectName { get; set; } = "";
        public double[] Offset { get; set; } = new double[3];
        public int? CrsEpsg { get; set; }
        public List<ExchangeLevel> Levels { get; set; } = new();
        public List<ExchangeElement> Elements { get; set; } = new();
        public string? JobId { get; set; }

        static readonly JsonSerializerOptions Opts = new()
        {
            PropertyNameCaseInsensitive = true,
            PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        };

        public static ExchangeModel Parse(string json)
        {
            var m = JsonSerializer.Deserialize<ExchangeModel>(json, Opts)
                    ?? throw new InvalidDataException("empty exchange file");
            if (m.Schema != "scan2bim.revit/1")
                throw new InvalidDataException($"unsupported exchange schema '{m.Schema}'");
            return m;
        }

        /// <summary>Offline path: a revit_package.zip downloaded from the web app, or a bare JSON file.</summary>
        public static ExchangeModel Load(string path)
        {
            if (path.EndsWith(".zip", System.StringComparison.OrdinalIgnoreCase))
            {
                using var z = ZipFile.OpenRead(path);
                var entry = z.GetEntry("model.revit.json") ?? throw new InvalidDataException("model.revit.json missing in package");
                using var r = new StreamReader(entry.Open());
                return Parse(r.ReadToEnd());
            }
            return Parse(File.ReadAllText(path));
        }
    }
}

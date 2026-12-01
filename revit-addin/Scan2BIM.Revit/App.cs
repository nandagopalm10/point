using System;
using System.Linq;
using System.Reflection;
using System.Text;
using Form = System.Windows.Forms.Form;
using ListBox = System.Windows.Forms.ListBox;
using Button = System.Windows.Forms.Button;
using Label = System.Windows.Forms.Label;
using TextBox = System.Windows.Forms.TextBox;
using DockStyle = System.Windows.Forms.DockStyle;
using DialogResult = System.Windows.Forms.DialogResult;
using OpenFileDialog = System.Windows.Forms.OpenFileDialog;
using FormStartPosition = System.Windows.Forms.FormStartPosition;
using TaskDialog = Autodesk.Revit.UI.TaskDialog;
using Autodesk.Revit.Attributes;
using Autodesk.Revit.DB;
using Autodesk.Revit.UI;

namespace Scan2BIM.Revit
{
    public sealed class App : IExternalApplication
    {
        public Result OnStartup(UIControlledApplication app)
        {
            const string tab = "Scan2BIM";
            try { app.CreateRibbonTab(tab); } catch (Autodesk.Revit.Exceptions.ArgumentException) { /* tab exists */ }
            var panel = app.CreateRibbonPanel(tab, "Reconstruction");
            var asm = Assembly.GetExecutingAssembly().Location;
            panel.AddItem(new PushButtonData("s2b_import", "Import\njob", asm, typeof(ImportJobCommand).FullName)
            { ToolTip = "Download a completed Scan2BIM reconstruction and create native Revit elements" });
            panel.AddItem(new PushButtonData("s2b_file", "Import\npackage", asm, typeof(ImportFileCommand).FullName)
            { ToolTip = "Import a revit_package.zip / model.revit.json exported from the web application (offline)" });
            panel.AddItem(new PushButtonData("s2b_summary", "Review\nuncertain", asm, typeof(ReviewCommand).FullName)
            { ToolTip = "Select elements Scan2BIM marked uncertain for review" });
            panel.AddItem(new PushButtonData("s2b_settings", "Server\nsettings", asm, typeof(SettingsCommand).FullName));
            return Result.Succeeded;
        }

        public Result OnShutdown(UIControlledApplication app) => Result.Succeeded;

        internal static Result RunImport(Document doc, ExchangeModel model, ApiClient? api)
        {
            if (doc.IsFamilyDocument)
            {
                TaskDialog.Show("Scan2BIM", "Open a project (not a family) before importing.");
                return Result.Cancelled;
            }
            var t0 = DateTime.Now;
            var imp = new Importer(doc, model);
            imp.Run();
            var secs = (DateTime.Now - t0).TotalSeconds;
            var sb = new StringBuilder();
            sb.AppendLine($"Project: {model.ProjectName}   ({model.Elements.Count} elements in {secs:0} s)");
            foreach (var kv in imp.Stats.OrderBy(k => k.Key))
                sb.AppendLine($"{kv.Key,-14} created {kv.Value.ok,5}   failed {kv.Value.failed,4}" +
                              (kv.Value.directShape > 0 ? $"   (DirectShape {kv.Value.directShape})" : ""));
            int uncertain = model.Elements.Count(e => e.Status == "uncertain");
            sb.AppendLine($"\nUncertain elements needing review: {uncertain} (parameter Scan2BIM_Status = uncertain)");
            if (imp.Errors.Count > 0) sb.AppendLine($"\nFirst errors:\n  " + string.Join("\n  ", imp.Errors.Take(12)));
            var td = new TaskDialog("Scan2BIM reconstruction summary") { MainInstruction = "Import finished", MainContent = sb.ToString() };
            td.Show();
            if (api != null && model.JobId != null)
            {
                try
                {
                    api.PostReport(model.JobId, new
                    {
                        revit_version = doc.Application.VersionNumber,
                        document = doc.Title,
                        seconds = secs,
                        stats = imp.Stats.ToDictionary(k => k.Key, k => new { created = k.Value.ok, failed = k.Value.failed, direct_shape = k.Value.directShape }),
                        errors = imp.Errors.Take(200).ToList(),
                    });
                }
                catch (Exception ex)
                {
                    TaskDialog.Show("Scan2BIM", $"Import done, but the summary could not be sent to the server:\n{ex.Message}");
                }
            }
            return Result.Succeeded;
        }
    }

    [Transaction(TransactionMode.Manual)]
    public sealed class ImportJobCommand : IExternalCommand
    {
        public Result Execute(ExternalCommandData data, ref string message, ElementSet elements)
        {
            var settings = Settings.Load();
            var api = new ApiClient(settings);
            try
            {
                var jobs = api.ListJobs();
                if (jobs.Count == 0)
                {
                    TaskDialog.Show("Scan2BIM", $"No completed reconstructions on {settings.ServerUrl}.");
                    return Result.Cancelled;
                }
                using var form = new JobPicker(jobs);
                if (form.ShowDialog() != DialogResult.OK || form.Selected == null) return Result.Cancelled;
                var model = api.DownloadModel(form.Selected);
                return App.RunImport(data.Application.ActiveUIDocument.Document, model, api);
            }
            catch (Exception ex)
            {
                message = ex.Message;
                return Result.Failed;
            }
        }
    }

    [Transaction(TransactionMode.Manual)]
    public sealed class ImportFileCommand : IExternalCommand
    {
        public Result Execute(ExternalCommandData data, ref string message, ElementSet elements)
        {
            using var dlg = new OpenFileDialog { Filter = "Scan2BIM package (*.zip;*.json)|*.zip;*.json", Title = "Scan2BIM package" };
            if (dlg.ShowDialog() != DialogResult.OK) return Result.Cancelled;
            try
            {
                return App.RunImport(data.Application.ActiveUIDocument.Document, ExchangeModel.Load(dlg.FileName), null);
            }
            catch (Exception ex)
            {
                message = ex.Message;
                return Result.Failed;
            }
        }
    }

    [Transaction(TransactionMode.ReadOnly)]
    public sealed class ReviewCommand : IExternalCommand
    {
        public Result Execute(ExternalCommandData data, ref string message, ElementSet elements)
        {
            var uidoc = data.Application.ActiveUIDocument;
            var ids = new FilteredElementCollector(uidoc.Document).WhereElementIsNotElementType()
                .Where(e => e.LookupParameter("Scan2BIM_Status")?.AsString() == "uncertain")
                .Select(e => e.Id).ToList();
            uidoc.Selection.SetElementIds(ids);
            TaskDialog.Show("Scan2BIM", $"{ids.Count} uncertain elements selected. Check their Scan2BIM_Deviation_mm / Scan2BIM_Coverage parameters.");
            return Result.Succeeded;
        }
    }

    [Transaction(TransactionMode.ReadOnly)]
    public sealed class SettingsCommand : IExternalCommand
    {
        public Result Execute(ExternalCommandData data, ref string message, ElementSet elements)
        {
            var s = Settings.Load();
            using var form = new SettingsForm(s);
            if (form.ShowDialog() == DialogResult.OK) s.Save();
            return Result.Succeeded;
        }
    }

    sealed class JobPicker : Form
    {
        readonly ListBox _list = new() { Dock = DockStyle.Fill, Font = new System.Drawing.Font("Consolas", 9) };
        public RemoteJob? Selected => _list.SelectedItem as RemoteJob;

        public JobPicker(System.Collections.Generic.List<RemoteJob> jobs)
        {
            Text = "Scan2BIM – select reconstruction";
            Width = 760; Height = 420;
            StartPosition = FormStartPosition.CenterScreen;
            foreach (var j in jobs) _list.Items.Add(j);
            if (jobs.Count > 0) _list.SelectedIndex = 0;
            var ok = new Button { Text = "Import", DialogResult = DialogResult.OK, Dock = DockStyle.Bottom, Height = 34 };
            _list.DoubleClick += (_, _) => { DialogResult = DialogResult.OK; Close(); };
            Controls.Add(_list);
            Controls.Add(ok);
            AcceptButton = ok;
        }
    }

    sealed class SettingsForm : Form
    {
        public SettingsForm(Settings s)
        {
            Text = "Scan2BIM server";
            Width = 460; Height = 190;
            StartPosition = FormStartPosition.CenterScreen;
            var url = new TextBox { Text = s.ServerUrl, Left = 110, Top = 15, Width = 310 };
            var tok = new TextBox { Text = s.Token, Left = 110, Top = 50, Width = 310, UseSystemPasswordChar = true };
            Controls.Add(new Label { Text = "Server URL", Left = 10, Top = 18, Width = 95 });
            Controls.Add(new Label { Text = "API token", Left = 10, Top = 53, Width = 95 });
            Controls.Add(url);
            Controls.Add(tok);
            var ok = new Button { Text = "Save", Left = 340, Top = 95, Width = 80, DialogResult = DialogResult.OK };
            ok.Click += (_, _) => { s.ServerUrl = url.Text.Trim(); s.Token = tok.Text.Trim(); };
            Controls.Add(ok);
            AcceptButton = ok;
        }
    }
}

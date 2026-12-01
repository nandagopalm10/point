using Scan2BIM.Revit;

// Usage: Scan2BIM.ExchangeCheck <revit_package.zip | model.revit.json>
// Verifies that every element exposes the geometry keys the add-in's creation method reads.
var model = ExchangeModel.Load(args[0]);
var required = new Dictionary<string, string[]>
{
    ["Wall.Create"] = new[] { "start", "end", "thickness", "base_z", "height" },
    ["Floor.Create"] = new[] { "outline", "z" },
    ["Ceiling.Create"] = new[] { "outline", "z" },
    ["FamilyInstance.Door"] = new[] { "host", "offset", "width", "height", "sill" },
    ["FamilyInstance.Window"] = new[] { "host", "offset", "width", "height", "sill" },
    ["FamilyInstance.StructuralColumn"] = new[] { "center", "base_z", "height" },
    ["FamilyInstance.StructuralFraming"] = new[] { "start", "end" },
    ["Room"] = new[] { "outline", "z" },
};
var levelIds = model.Levels.Select(l => l.Id).ToHashSet();
var ids = model.Elements.Select(e => e.Id).ToHashSet();
int problems = 0;
var byMethod = new SortedDictionary<string, int>();
foreach (var e in model.Elements)
{
    byMethod[e.Method] = byMethod.GetValueOrDefault(e.Method) + 1;
    if (required.TryGetValue(e.Method, out var keys))
        foreach (var k in keys)
            if (!e.Geometry.TryGetProperty(k, out _)) { problems++; if (problems < 20) Console.WriteLine($"{e.Id} ({e.Method}) missing '{k}'"); }
    if (e.Method == "DirectShape" && e.S("kind") is not ("plane_polygon" or "box" or "linear" or "stair" or "column" or "mesh"))
    { problems++; Console.WriteLine($"{e.Id}: DirectShape kind '{e.S("kind")}' not supported by the importer"); }
    if (e.Method.StartsWith("FamilyInstance.D") || e.Method.StartsWith("FamilyInstance.W"))
        if (e.S("host") is string h && !ids.Contains(h)) { problems++; Console.WriteLine($"{e.Id}: host {h} missing"); }
    if (e.LevelId != null && !levelIds.Contains(e.LevelId)) { problems++; Console.WriteLine($"{e.Id}: unknown level {e.LevelId}"); }
}
Console.WriteLine($"schema {model.Schema}, project '{model.ProjectName}', offset [{string.Join(", ", model.Offset)}], levels {model.Levels.Count}, elements {model.Elements.Count}");
foreach (var kv in byMethod) Console.WriteLine($"  {kv.Key,-36} {kv.Value,6}");
Console.WriteLine(problems == 0 ? "CONTRACT OK" : $"CONTRACT PROBLEMS: {problems}");
return problems == 0 ? 0 : 1;

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Autodesk.Revit.ApplicationServices;
using Autodesk.Revit.DB;
using Autodesk.Revit.DB.Architecture;
using Autodesk.Revit.DB.Structure;

namespace Scan2BIM.Revit
{
    /// <summary>Creates native, editable Revit elements from a Scan2BIM exchange model.</summary>
    public sealed class Importer
    {
        readonly Document _doc;
        readonly Application _app;
        readonly ExchangeModel _m;
        readonly Dictionary<string, Level> _levels = new();
        readonly Dictionary<string, ElementId> _created = new();
        readonly Dictionary<string, Wall> _walls = new();
        readonly Dictionary<double, WallType> _wallTypes = new();
        readonly Dictionary<string, FamilySymbol> _openingTypes = new();
        public readonly Dictionary<string, (int ok, int failed, int directShape)> Stats = new();
        public readonly List<string> Errors = new();
        XYZ _origin = XYZ.Zero;   // model offset (metres) subtracted so geometry stays near the internal origin

        static readonly string[] ParamNames =
            { "Scan2BIM_Id", "Scan2BIM_Status", "Scan2BIM_Confidence", "Scan2BIM_Deviation_mm", "Scan2BIM_Coverage" };

        public Importer(Document doc, ExchangeModel model)
        {
            _doc = doc;
            _app = doc.Application;
            _m = model;
        }

        static double Ft(double metres) => UnitUtils.ConvertToInternalUnits(metres, UnitTypeId.Meters);
        XYZ P(double x, double y, double z) => new(Ft(x - _m.Offset[0]), Ft(y - _m.Offset[1]), Ft(z - _m.Offset[2]));
        XYZ P2(double[] p, double z) => P(p[0], p[1], z);

        void Count(string cat, bool ok, bool ds = false)
        {
            Stats.TryGetValue(cat, out var s);
            Stats[cat] = ok ? (s.ok + 1, s.failed, s.directShape + (ds ? 1 : 0)) : (s.ok, s.failed + 1, s.directShape);
        }

        public void Run()
        {
            using var group = new TransactionGroup(_doc, "Scan2BIM import");
            group.Start();
            Step("Scan2BIM: coordinates & parameters", () => { SetProjectPosition(); EnsureSharedParameters(); });
            Step("Scan2BIM: levels", CreateLevels);
            var order = new[] { "terrain", "water", "vegetation", "paving", "wall", "slab", "floor", "floor_finish", "ceiling", "roof", "column", "beam", "door", "window",
                                "stair", "railing", "furniture", "equipment", "pipe", "duct", "cable_tray", "unclassified", "space" };
            foreach (var cat in order)
            {
                var items = _m.Elements.Where(e => e.Category == cat).ToList();
                if (items.Count == 0) continue;
                Step($"Scan2BIM: {cat} ({items.Count})", () =>
                {
                    foreach (var e in items)
                    {
                        try
                        {
                            var id = Create(e, out bool ds);
                            if (id != null && id != ElementId.InvalidElementId)
                            {
                                _created[e.Id] = id;
                                Tag(_doc.GetElement(id), e);
                                Count(cat, true, ds);
                            }
                            else Count(cat, false);
                        }
                        catch (Exception ex)
                        {
                            Count(cat, false);
                            if (Errors.Count < 200) Errors.Add($"{e.Category} {e.Id}: {ex.Message}");
                        }
                    }
                });
            }
            group.Assimilate();
        }

        void Step(string name, Action body)
        {
            using var t = new Transaction(_doc, name);
            var opts = t.GetFailureHandlingOptions();
            opts.SetFailuresPreprocessor(new WarningSwallower());
            t.SetFailureHandlingOptions(opts);
            t.Start();
            body();
            t.Commit();
        }

        // ------------------------------------------------------------- setup
        void SetProjectPosition()
        {
            // keep the scan's original coordinates as the shared survey position
            var loc = _doc.ActiveProjectLocation;
            var pos = new ProjectPosition(Ft(_m.Offset[0]), Ft(_m.Offset[1]), Ft(_m.Offset[2]), 0.0);
            loc.SetProjectPosition(XYZ.Zero, pos);
        }

        void EnsureSharedParameters()
        {
            var path = Path.Combine(Path.GetTempPath(), "Scan2BIM_SharedParameters.txt");
            if (!File.Exists(path)) File.WriteAllText(path, "");
            var previous = _app.SharedParametersFilename;
            _app.SharedParametersFilename = path;
            try
            {
                var file = _app.OpenSharedParameterFile();
                var group = file.Groups.get_Item("Scan2BIM") ?? file.Groups.Create("Scan2BIM");
                var cats = _app.Create.NewCategorySet();
                foreach (var bic in new[] { BuiltInCategory.OST_Walls, BuiltInCategory.OST_Floors, BuiltInCategory.OST_Ceilings,
                                            BuiltInCategory.OST_Roofs, BuiltInCategory.OST_Doors, BuiltInCategory.OST_Windows,
                                            BuiltInCategory.OST_StructuralColumns, BuiltInCategory.OST_StructuralFraming,
                                            BuiltInCategory.OST_Stairs, BuiltInCategory.OST_Furniture,
                                            BuiltInCategory.OST_GenericModel, BuiltInCategory.OST_Rooms })
                {
                    var c = Category.GetCategory(_doc, bic);
                    if (c != null && c.AllowsBoundParameters) cats.Insert(c);
                }
                foreach (var name in ParamNames)
                {
                    var def = group.Definitions.get_Item(name) ??
                              group.Definitions.Create(new ExternalDefinitionCreationOptions(name, SpecTypeId.String.Text));
                    if (!_doc.ParameterBindings.Contains(def))
                        _doc.ParameterBindings.Insert(def, _app.Create.NewInstanceBinding(cats), GroupTypeId.IdentityData);
                }
            }
            finally
            {
                _app.SharedParametersFilename = previous;
            }
        }

        void Tag(Element? el, ExchangeElement e)
        {
            if (el == null) return;
            void Set(string n, string v) { var p = el.LookupParameter(n); if (p != null && !p.IsReadOnly) p.Set(v); }
            Set("Scan2BIM_Id", e.Id);
            Set("Scan2BIM_Status", e.Status);
            Set("Scan2BIM_Confidence", e.Confidence.ToString("0.00"));
            var dev = e.QualityNum("p2s_mean");
            if (dev.HasValue) Set("Scan2BIM_Deviation_mm", (dev.Value * 1000).ToString("0.0"));
            var cov = e.QualityNum("coverage");
            if (cov.HasValue) Set("Scan2BIM_Coverage", (cov.Value * 100).ToString("0") + "%");
            var comments = el.get_Parameter(BuiltInParameter.ALL_MODEL_INSTANCE_COMMENTS);
            if (comments != null && !comments.IsReadOnly)
                comments.Set($"Scan2BIM {e.Category} {e.Status} conf={e.Confidence:0.00}");
        }

        void CreateLevels()
        {
            var existing = new FilteredElementCollector(_doc).OfClass(typeof(Level)).Cast<Level>().ToList();
            foreach (var lv in _m.Levels.OrderBy(l => l.Elevation))
            {
                var elev = Ft(lv.Elevation - _m.Offset[2]);
                var match = existing.FirstOrDefault(l => Math.Abs(l.Elevation - elev) < Ft(0.05));
                if (match == null)
                {
                    match = Level.Create(_doc, elev);
                    var name = $"Scan2BIM {lv.Name}";
                    if (!existing.Any(l => l.Name == name)) match.Name = name;
                    existing.Add(match);
                }
                _levels[lv.Id] = match;
            }
        }

        Level LevelFor(ExchangeElement e, double z)
        {
            if (e.LevelId != null && _levels.TryGetValue(e.LevelId, out var l)) return l;
            var zf = Ft(z - _m.Offset[2]);
            var all = new FilteredElementCollector(_doc).OfClass(typeof(Level)).Cast<Level>().ToList();
            return all.OrderBy(x => Math.Abs(x.Elevation - zf)).First();
        }

        // ------------------------------------------------------------- dispatch
        ElementId? Create(ExchangeElement e, out bool directShape)
        {
            directShape = false;
            switch (e.Category)
            {
                case "wall": return CreateWall(e);
                case "slab":
                case "floor":
                    if (e.S("kind") == "mesh") { directShape = true; return CreateDirectShape(e); }  // site floor (ground-following)
                    return CreateFloor(e);
                case "paving":
                    if (e.S("kind") == "plane_polygon") { directShape = true; return CreateDirectShape(e); }  // sloped road plane
                    return CreateFloor(e);
                case "floor_finish": return CreateFloor(e);
                case "ceiling":
                    if (e.S("kind") == "plane_polygon") { directShape = true; return CreateDirectShape(e); }  // sloped ceiling
                    return CreateCeiling(e);
                case "door":
                case "window": return CreateOpening(e, ref directShape);
                case "column": return CreateColumn(e, ref directShape);
                case "beam": return CreateBeam(e, ref directShape);
                case "space": return CreateRoom(e);
                default:
                    directShape = true;
                    return CreateDirectShape(e);
            }
        }

        // ------------------------------------------------------------- walls
        WallType WallTypeFor(double thicknessM)
        {
            var key = Math.Round(thicknessM, 3);
            if (_wallTypes.TryGetValue(key, out var wt)) return wt;
            var name = $"Scan2BIM Wall {key * 1000:0} mm";
            wt = new FilteredElementCollector(_doc).OfClass(typeof(WallType)).Cast<WallType>().FirstOrDefault(t => t.Name == name)!;
            if (wt == null)
            {
                var basic = new FilteredElementCollector(_doc).OfClass(typeof(WallType)).Cast<WallType>()
                    .FirstOrDefault(t => t.Kind == WallKind.Basic && t.GetCompoundStructure()?.LayerCount == 1)
                    ?? new FilteredElementCollector(_doc).OfClass(typeof(WallType)).Cast<WallType>().First(t => t.Kind == WallKind.Basic);
                wt = (WallType)basic.Duplicate(name);
                var cs = wt.GetCompoundStructure();
                var idx = cs.GetFirstCoreLayerIndex();
                if (idx < 0) idx = 0;
                cs.SetLayerWidth(idx, Ft(key));
                for (int i = cs.LayerCount - 1; i >= 0; i--)
                    if (i != idx) cs.DeleteLayer(i);
                var mat = MaterialFor("Scan2BIM Wall");
                cs.SetMaterialId(0, mat);
                wt.SetCompoundStructure(cs);
            }
            _wallTypes[key] = wt;
            return wt;
        }

        ElementId MaterialFor(string name)
        {
            var m = new FilteredElementCollector(_doc).OfClass(typeof(Material)).Cast<Material>().FirstOrDefault(x => x.Name == name);
            return m?.Id ?? Material.Create(_doc, name);
        }

        ElementId? CreateWall(ExchangeElement e)
        {
            var s = e.Vec("start")!; var en = e.Vec("end")!;
            var baseZ = e.G("base_z"); var h = e.G("height"); var t = e.G("thickness", 0.15);
            var level = LevelFor(e, baseZ);
            var a = P2(s, baseZ); var b = P2(en, baseZ);
            if (a.DistanceTo(b) < _app.ShortCurveTolerance * 2) return null;
            var line = Line.CreateBound(new XYZ(a.X, a.Y, level.Elevation), new XYZ(b.X, b.Y, level.Elevation));
            var wt = WallTypeFor(t);
            var offset = Ft(baseZ - _m.Offset[2]) - level.Elevation;
            Wall wall;
            var prof = e.Geometry.TryGetProperty("top_profile", out var tp) && tp.ValueKind == System.Text.Json.JsonValueKind.Array
                ? e.Points("top_profile") : null;
            if (e.Geometry.TryGetProperty("curve", out var cv) && cv.ValueKind == System.Text.Json.JsonValueKind.Object)
            {
                // circular-arc wall: native Revit arc wall on its centreline
                var cArr = cv.GetProperty("center");
                var c = P2(new[] { cArr[0].GetDouble(), cArr[1].GetDouble() }, baseZ);
                var arc = Arc.Create(new XYZ(c.X, c.Y, level.Elevation), Ft(cv.GetProperty("radius").GetDouble()),
                                     cv.GetProperty("a0").GetDouble(), cv.GetProperty("a1").GetDouble(),
                                     XYZ.BasisX, XYZ.BasisY);
                wall = Wall.Create(_doc, arc, wt.Id, level.Id, Ft(h), offset, false, false);
            }
            else if (prof != null && prof.Count >= 2)
            {
                // gable / sloped top: closed elevation profile in the wall plane
                var dir = (b - a).Normalize();
                var L = a.DistanceTo(b);
                var pts = new List<XYZ> { a, b };
                foreach (var p in Enumerable.Reverse(prof))
                {
                    var sAlong = Math.Min(Math.Max(Ft(p[0]), 0), L);
                    var z = Math.Max(Ft(p[1]), Ft(0.05));
                    pts.Add(a + dir * sAlong + XYZ.BasisZ * z);
                }
                var clean = new List<XYZ>();
                foreach (var p in pts)
                    if (clean.Count == 0 || clean[^1].DistanceTo(p) > _app.ShortCurveTolerance * 2) clean.Add(p);
                if (clean[^1].DistanceTo(clean[0]) < _app.ShortCurveTolerance * 2) clean.RemoveAt(clean.Count - 1);
                var curves = new List<Curve>();
                for (int i = 0; i < clean.Count; i++)
                    curves.Add(Line.CreateBound(clean[i], clean[(i + 1) % clean.Count]));
                var normal = dir.CrossProduct(XYZ.BasisZ).Normalize();
                wall = Wall.Create(_doc, curves, wt.Id, level.Id, false, normal);
            }
            else
            {
                wall = Wall.Create(_doc, line, wt.Id, level.Id, Ft(h), offset, false, false);
            }
            wall.get_Parameter(BuiltInParameter.WALL_KEY_REF_PARAM)?.Set((int)WallLocationLine.WallCenterline);
            _walls[e.Id] = wall;
            return wall.Id;
        }

        // ------------------------------------------------------------- floors / ceilings
        CurveLoop? Loop(ExchangeElement e, double z)
        {
            var pts = e.Points("outline").Select(p => P2(p, z)).ToList();
            var clean = new List<XYZ>();
            foreach (var p in pts)
                if (clean.Count == 0 || clean[^1].DistanceTo(p) > _app.ShortCurveTolerance * 2) clean.Add(p);
            if (clean.Count > 1 && clean[^1].DistanceTo(clean[0]) < _app.ShortCurveTolerance * 2) clean.RemoveAt(clean.Count - 1);
            if (clean.Count < 3) return null;
            var loop = new CurveLoop();
            for (int i = 0; i < clean.Count; i++) loop.Append(Line.CreateBound(clean[i], clean[(i + 1) % clean.Count]));
            if (!loop.IsCounterclockwise(XYZ.BasisZ)) loop.Flip();
            return loop;
        }

        ElementId? CreateFloor(ExchangeElement e)
        {
            var z = e.G("z");
            var level = LevelFor(e, z);
            var loop = Loop(e, z);
            if (loop == null) return null;
            var thick = e.G("thickness", 0.2);
            var ft = FloorTypeFor(thick);
            var floor = Floor.Create(_doc, new List<CurveLoop> { loop }, ft.Id, level.Id);
            floor.get_Parameter(BuiltInParameter.FLOOR_HEIGHTABOVELEVEL_PARAM)?.Set(Ft(z - _m.Offset[2]) - level.Elevation);
            return floor.Id;
        }

        FloorType FloorTypeFor(double thicknessM)
        {
            var name = $"Scan2BIM Floor {thicknessM * 1000:0} mm";
            var ft = new FilteredElementCollector(_doc).OfClass(typeof(FloorType)).Cast<FloorType>().FirstOrDefault(t => t.Name == name);
            if (ft != null) return ft;
            var basic = new FilteredElementCollector(_doc).OfClass(typeof(FloorType)).Cast<FloorType>()
                .First(t => !t.IsFoundationSlab && t.GetCompoundStructure() != null);
            ft = (FloorType)basic.Duplicate(name);
            var cs = ft.GetCompoundStructure();
            for (int i = cs.LayerCount - 1; i > 0; i--) cs.DeleteLayer(i);
            cs.SetLayerWidth(0, Ft(Math.Max(thicknessM, 0.01)));
            ft.SetCompoundStructure(cs);
            return ft;
        }

        ElementId? CreateCeiling(ExchangeElement e)
        {
            var z = e.G("z");
            var level = LevelFor(e, z);
            var loop = Loop(e, z);
            if (loop == null) return null;
            var type = new FilteredElementCollector(_doc).OfClass(typeof(CeilingType)).FirstElementId();
            var c = Ceiling.Create(_doc, new List<CurveLoop> { loop }, type, level.Id);
            c.get_Parameter(BuiltInParameter.CEILING_HEIGHTABOVELEVEL_PARAM)?.Set(Ft(z - _m.Offset[2]) - level.Elevation);
            return c.Id;
        }

        // ------------------------------------------------------------- doors / windows
        ElementId? CreateOpening(ExchangeElement e, ref bool directShape)
        {
            var hostId = e.S("host");
            if (hostId == null || !_walls.TryGetValue(hostId, out var wall)) throw new InvalidOperationException("host wall was not created");
            var host = _m.Elements.First(x => x.Id == hostId);
            var s = host.Vec("start")!; var en = host.Vec("end")!;
            var baseZ = e.G("base_z", host.G("base_z"));
            var a = P2(s, baseZ); var b = P2(en, baseZ);
            var dir = (b - a).Normalize();
            var off = Ft(e.G("offset")); var w = Ft(e.G("width")); var h = Ft(e.G("height")); var sill = Ft(e.G("sill"));
            var level = LevelFor(e, baseZ);
            var bic = e.Category == "door" ? BuiltInCategory.OST_Doors : BuiltInCategory.OST_Windows;
            var symbol = OpeningSymbol(bic, w, h);
            if (symbol == null)
            {
                // no loadable door/window family in the project: cut a native wall opening instead
                var p1 = a + dir * off + XYZ.BasisZ * sill;
                var p2 = a + dir * (off + w) + XYZ.BasisZ * (sill + h);
                var op = _doc.Create.NewOpening(wall, p1, p2);
                return op.Id;
            }
            var center = a + dir * (off + w / 2);
            var inst = _doc.Create.NewFamilyInstance(new XYZ(center.X, center.Y, level.Elevation), symbol, wall, level, StructuralType.NonStructural);
            if (e.Category == "window")
                inst.get_Parameter(BuiltInParameter.INSTANCE_SILL_HEIGHT_PARAM)?.Set(sill + Ft(baseZ - _m.Offset[2]) - level.Elevation);
            return inst.Id;
        }

        FamilySymbol? OpeningSymbol(BuiltInCategory bic, double wFt, double hFt)
        {
            var key = $"{bic}:{Math.Round(wFt, 3)}:{Math.Round(hFt, 3)}";
            if (_openingTypes.TryGetValue(key, out var cached)) return cached;
            var baseSym = new FilteredElementCollector(_doc).OfClass(typeof(FamilySymbol)).OfCategory(bic).Cast<FamilySymbol>()
                .FirstOrDefault(fs => fs.Family.FamilyPlacementType == FamilyPlacementType.OneLevelBasedHosted);
            if (baseSym == null) return null;
            var mm = (double ft) => UnitUtils.ConvertFromInternalUnits(ft, UnitTypeId.Millimeters);
            var name = $"Scan2BIM {mm(wFt):0} x {mm(hFt):0} mm";
            var sym = new FilteredElementCollector(_doc).OfClass(typeof(FamilySymbol)).OfCategory(bic).Cast<FamilySymbol>()
                .FirstOrDefault(fs => fs.Family.Id == baseSym.Family.Id && fs.Name == name);
            if (sym == null)
            {
                sym = (FamilySymbol)baseSym.Duplicate(name);
                (sym.get_Parameter(BuiltInParameter.FAMILY_WIDTH_PARAM) ?? sym.LookupParameter("Width"))?.Set(wFt);
                (sym.get_Parameter(BuiltInParameter.FAMILY_HEIGHT_PARAM) ?? sym.LookupParameter("Height"))?.Set(hFt);
            }
            if (!sym.IsActive) sym.Activate();
            _openingTypes[key] = sym;
            return sym;
        }

        // ------------------------------------------------------------- structure
        ElementId? CreateColumn(ExchangeElement e, ref bool directShape)
        {
            var sym = new FilteredElementCollector(_doc).OfClass(typeof(FamilySymbol)).OfCategory(BuiltInCategory.OST_StructuralColumns)
                .Cast<FamilySymbol>().FirstOrDefault();
            if (sym == null || e.S("kind") != "column") { directShape = true; return CreateDirectShape(e); }
            if (!sym.IsActive) sym.Activate();
            var c = e.Vec("center")!; var baseZ = e.G("base_z");
            var level = LevelFor(e, baseZ);
            var inst = _doc.Create.NewFamilyInstance(P2(c, baseZ), sym, level, StructuralType.Column);
            inst.get_Parameter(BuiltInParameter.FAMILY_BASE_LEVEL_OFFSET_PARAM)?.Set(Ft(baseZ - _m.Offset[2]) - level.Elevation);
            inst.get_Parameter(BuiltInParameter.FAMILY_TOP_LEVEL_PARAM)?.Set(level.Id);
            inst.get_Parameter(BuiltInParameter.FAMILY_TOP_LEVEL_OFFSET_PARAM)?.Set(Ft(baseZ + e.G("height") - _m.Offset[2]) - level.Elevation);
            return inst.Id;
        }

        ElementId? CreateBeam(ExchangeElement e, ref bool directShape)
        {
            var sym = new FilteredElementCollector(_doc).OfClass(typeof(FamilySymbol)).OfCategory(BuiltInCategory.OST_StructuralFraming)
                .Cast<FamilySymbol>().FirstOrDefault();
            var s = e.Vec("start"); var en = e.Vec("end");
            if (sym == null || s == null || en == null || s.Length < 3) { directShape = true; return CreateDirectShape(e); }
            if (!sym.IsActive) sym.Activate();
            var level = LevelFor(e, s[2]);
            var line = Line.CreateBound(P(s[0], s[1], s[2]), P(en[0], en[1], en[2]));
            var inst = _doc.Create.NewFamilyInstance(line, sym, level, StructuralType.Beam);
            return inst.Id;
        }

        ElementId? CreateRoom(ExchangeElement e)
        {
            var pts = e.Points("outline");
            if (pts.Count < 3) return null;
            var level = LevelFor(e, e.G("z"));
            double cx = pts.Average(p => p[0]), cy = pts.Average(p => p[1]);
            var room = _doc.Create.NewRoom(level, new UV(Ft(cx - _m.Offset[0]), Ft(cy - _m.Offset[1])));
            room.Name = e.Name;
            return room.Id;
        }

        // ------------------------------------------------------------- DirectShape fallback
        ElementId? CreateDirectShape(ExchangeElement e)
        {
            var cat = e.Category switch
            {
                "roof" => BuiltInCategory.OST_Roofs,
                "slab" => BuiltInCategory.OST_Floors,
                "floor" => BuiltInCategory.OST_Floors,
                "paving" => BuiltInCategory.OST_Floors,
                "ceiling" => BuiltInCategory.OST_Ceilings,
                "stair" => BuiltInCategory.OST_Stairs,
                "furniture" => BuiltInCategory.OST_Furniture,
                "pipe" => BuiltInCategory.OST_PipeCurves,
                "duct" => BuiltInCategory.OST_DuctCurves,
                "column" => BuiltInCategory.OST_StructuralColumns,
                "beam" => BuiltInCategory.OST_StructuralFraming,
                "railing" => BuiltInCategory.OST_StairsRailing,
                "terrain" => BuiltInCategory.OST_Topography,
                "water" => BuiltInCategory.OST_Topography,
                "vegetation" => BuiltInCategory.OST_Planting,
                _ => BuiltInCategory.OST_GenericModel,
            };
            var catId = new ElementId(cat);
            if (!DirectShape.IsValidCategoryId(catId, _doc)) catId = new ElementId(BuiltInCategory.OST_GenericModel);
            var shape = e.S("kind") == "mesh" ? Mesh(e) : Solids(e).Cast<GeometryObject>().ToList();
            if (shape.Count == 0) return null;
            var ds = DirectShape.CreateElement(_doc, catId);
            ds.ApplicationId = "Scan2BIM";
            ds.ApplicationDataId = e.Id;
            ds.SetShape(shape);
            ds.Name = e.Name;
            return ds.Id;
        }

        /// <summary>Triangle mesh (terrain) as tessellated geometry.</summary>
        List<GeometryObject> Mesh(ExchangeElement e)
        {
            var v = e.Points("vertices").Select(p => P(p[0], p[1], p[2])).ToList();
            var faces = e.Points("faces");
            var b = new TessellatedShapeBuilder { Target = TessellatedShapeBuilderTarget.AnyGeometry,
                                                 Fallback = TessellatedShapeBuilderFallback.Mesh };
            b.OpenConnectedFaceSet(false);
            foreach (var f in faces)
            {
                var tri = new List<XYZ> { v[(int)f[0]], v[(int)f[1]], v[(int)f[2]] };
                if (tri[0].DistanceTo(tri[1]) < _app.ShortCurveTolerance || tri[1].DistanceTo(tri[2]) < _app.ShortCurveTolerance) continue;
                b.AddFace(new TessellatedFace(tri, ElementId.InvalidElementId));
            }
            b.CloseConnectedFaceSet();
            b.Build();
            return b.GetBuildResult().GetGeometricalObjects().ToList();
        }

        List<Solid> Solids(ExchangeElement e)
        {
            var kind = e.S("kind");
            var list = new List<Solid>();
            switch (kind)
            {
                case "plane_polygon":
                {
                    var v = e.Points("vertices").Select(p => P(p[0], p[1], p[2])).ToList();
                    var n = e.Vec("normal")!;
                    var nrm = new XYZ(n[0], n[1], n[2]).Normalize();
                    var loop = new CurveLoop();
                    var clean = new List<XYZ>();
                    foreach (var p in v) if (clean.Count == 0 || clean[^1].DistanceTo(p) > _app.ShortCurveTolerance * 2) clean.Add(p);
                    if (clean.Count > 1 && clean[^1].DistanceTo(clean[0]) < _app.ShortCurveTolerance * 2) clean.RemoveAt(clean.Count - 1);
                    if (clean.Count < 3) break;
                    for (int i = 0; i < clean.Count; i++) loop.Append(Line.CreateBound(clean[i], clean[(i + 1) % clean.Count]));
                    list.Add(GeometryCreationUtilities.CreateExtrusionGeometry(new List<CurveLoop> { loop }, -nrm, Ft(e.G("thickness", 0.15))));
                    break;
                }
                case "box":
                {
                    var c = e.Vec("center")!; var sz = e.Vec("size")!; var r = e.G("rotation");
                    var ux = new XYZ(Math.Cos(r), Math.Sin(r), 0); var uy = new XYZ(-Math.Sin(r), Math.Cos(r), 0);
                    var b0 = P(c[0], c[1], c[2] - sz[2] / 2);
                    double hx = Ft(Math.Max(sz[0], 0.01)) / 2, hy = Ft(Math.Max(sz[1], 0.01)) / 2;
                    var corners = new[] { b0 - ux * hx - uy * hy, b0 + ux * hx - uy * hy, b0 + ux * hx + uy * hy, b0 - ux * hx + uy * hy };
                    var loop = new CurveLoop();
                    for (int i = 0; i < 4; i++) loop.Append(Line.CreateBound(corners[i], corners[(i + 1) % 4]));
                    list.Add(GeometryCreationUtilities.CreateExtrusionGeometry(new List<CurveLoop> { loop }, XYZ.BasisZ, Ft(Math.Max(sz[2], 0.01))));
                    break;
                }
                case "linear":
                {
                    var s = e.Vec("start")!; var en = e.Vec("end")!;
                    var a = P(s[0], s[1], s[2]); var b = P(en[0], en[1], en[2]);
                    var d = (b - a).Normalize();
                    var plane = Plane.CreateByNormalAndOrigin(d, a);
                    CurveLoop loop;
                    if (e.S("profile") == "circle")
                    {
                        var rad = Ft(Math.Max(e.G("diameter", 0.05) / 2, 0.005));
                        loop = new CurveLoop();
                        loop.Append(Arc.Create(plane, rad, 0, Math.PI));
                        loop.Append(Arc.Create(plane, rad, Math.PI, 2 * Math.PI));
                    }
                    else
                    {
                        double hw = Ft(e.G("width", 0.2)) / 2, hh = Ft(e.G("height", 0.3)) / 2;
                        var u = plane.XVec; var v = plane.YVec;
                        var c = new[] { a - u * hw - v * hh, a + u * hw - v * hh, a + u * hw + v * hh, a - u * hw + v * hh };
                        loop = new CurveLoop();
                        for (int i = 0; i < 4; i++) loop.Append(Line.CreateBound(c[i], c[(i + 1) % 4]));
                    }
                    list.Add(GeometryCreationUtilities.CreateExtrusionGeometry(new List<CurveLoop> { loop }, d, a.DistanceTo(b)));
                    break;
                }
                case "stair":
                {
                    var st = e.Vec("start")!; var dv = e.Vec("direction")!;
                    var d = new XYZ(dv[0], dv[1], 0).Normalize(); var side = XYZ.BasisZ.CrossProduct(d);
                    double w = Ft(e.G("width", 1.0)), riser = Ft(e.G("riser", 0.17)), tread = Ft(e.G("tread", 0.28));
                    int n = (int)e.G("riser_count", 3);
                    var o = P(st[0], st[1], e.G("base_z"));
                    for (int i = 0; i < n - 1; i++)
                    {
                        var p0 = o + d * (i * tread) - side * (w / 2);
                        var c = new[] { p0, p0 + d * tread, p0 + d * tread + side * w, p0 + side * w };
                        var loop = new CurveLoop();
                        for (int k = 0; k < 4; k++) loop.Append(Line.CreateBound(c[k], c[(k + 1) % 4]));
                        list.Add(GeometryCreationUtilities.CreateExtrusionGeometry(new List<CurveLoop> { loop }, XYZ.BasisZ, riser * (i + 1)));
                    }
                    break;
                }
                case "column":
                {
                    var c = e.Vec("center")!; var baseZ = e.G("base_z");
                    var o = P2(c, baseZ);
                    CurveLoop loop = new();
                    if (e.S("profile") == "circle")
                    {
                        var plane = Plane.CreateByNormalAndOrigin(XYZ.BasisZ, o);
                        var rad = Ft(e.G("diameter", 0.3) / 2);
                        loop.Append(Arc.Create(plane, rad, 0, Math.PI));
                        loop.Append(Arc.Create(plane, rad, Math.PI, 2 * Math.PI));
                    }
                    else
                    {
                        var r = e.G("rotation");
                        var ux = new XYZ(Math.Cos(r), Math.Sin(r), 0); var uy = new XYZ(-Math.Sin(r), Math.Cos(r), 0);
                        double hx = Ft(e.G("width", 0.3)) / 2, hy = Ft(e.G("depth", 0.3)) / 2;
                        var cc = new[] { o - ux * hx - uy * hy, o + ux * hx - uy * hy, o + ux * hx + uy * hy, o - ux * hx + uy * hy };
                        for (int k = 0; k < 4; k++) loop.Append(Line.CreateBound(cc[k], cc[(k + 1) % 4]));
                    }
                    list.Add(GeometryCreationUtilities.CreateExtrusionGeometry(new List<CurveLoop> { loop }, XYZ.BasisZ, Ft(e.G("height", 2.7))));
                    break;
                }
            }
            return list;
        }
    }

    /// <summary>Deletes warnings (e.g. "wall slightly off axis") so batch creation is not interrupted;
    /// errors still roll back the offending transaction.</summary>
    sealed class WarningSwallower : IFailuresPreprocessor
    {
        public FailureProcessingResult PreprocessFailures(FailuresAccessor fa)
        {
            foreach (var f in fa.GetFailureMessages())
                if (f.GetSeverity() == FailureSeverity.Warning) fa.DeleteWarning(f);
            return FailureProcessingResult.Continue;
        }
    }
}

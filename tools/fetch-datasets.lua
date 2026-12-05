--! @file fetch-datasets.lua
--! Downloads and prepares real-world point-cloud datasets into ./datasets
--! for the benchmarks.comparative target and the render.autzen demo. Invoked via:
--!
--!     xmake run fetch-datasets
--!
--! Files already present are skipped, so re-running is cheap and offline-safe.
--! All sources are freely redistributable for research/benchmarking purposes:
--!   - bunny / dragon : Stanford 3D Scanning Repository, mirrored by the Georgia
--!                      Tech Large Geometric Models Archive
--!   - cities         : GeoNames (CC-BY 4.0), converted from TSV to lon-lat-elev XYZ
--!   - autzen         : PDAL sample LiDAR scan (LASzip-compressed)
--!
--! All logic lives inside on_run: xmake sandboxes each script scope differently,
--! and only there are the os/net/archive APIs guaranteed to be bound correctly.
--! Deliberately avoids post-5.1 syntax (goto, integer division, ...) for
--! compatibility with older embedded Lua runtimes.

local datasets_root = path.join(os.projectdir(), "datasets")
local tmp_root = path.join(datasets_root, ".tmp")

-- Ordered list so repeated runs produce stable output.
local manifest = {
    {
        name = "bunny",
        urls = {
            -- Georgia Tech mirror first: graphics.stanford.edu is unreachable from
            -- some networks, and this copy is already just the reconstruction.
            {url = "https://sites.cc.gatech.edu/data_files/large_models/bunny.ply.gz",
             keep = "bunny.ply"},
            {url = "https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz",
             keep = "bun_zipper.ply"}
        },
        archive = true,
        out = "bunny.ply"
    },
    {
        name = "dragon",
        urls = {
            {url = "https://sites.cc.gatech.edu/data_files/large_models/dragon.ply.gz",
             keep = "dragon.ply"},
            {url = "https://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz",
             keep = "dragon_vrip.ply"}
        },
        archive = true,
        out = "dragon.ply"
    },
    {
        name = "cities",
        urls = {"https://download.geonames.org/export/dump/cities500.zip"},
        archive = true,
        keep = "cities500.txt",
        out = "cities.xyz",
        geonames = true
    },
    {
        name = "autzen",
        urls = {"https://media.githubusercontent.com/media/PDAL/data/main/autzen/autzen.laz"},
        out = "autzen.laz"
    }
}

target("fetch-datasets")
    set_kind("phony")
    set_default(false)
    on_run(function()
        local http = import("net.http", {anonymous = true})
        local archive = import("utils.archive", {anonymous = true})

        -- Converts a GeoNames TSV dump (tab separated, lat=field5, lon=field6,
        -- elev=field16) into a plain "lon lat elev" XYZ file loadable by kdbench.
        local function geonames_to_xyz(src, dst)
            local fin = io.open(src, "r")
            if not fin then
                raise("cannot read %s", src)
            end
            local fout = io.open(dst, "w")
            local count = 0
            for line in fin:lines() do
                local fields = {}
                line:gsub("([^\t]*)\t", function(c)
                    fields[#fields + 1] = c
                end)
                local lat = tonumber(fields[5])
                local lon = tonumber(fields[6])
                if lat and lon then
                    local elev = tonumber(fields[16]) or 0.0
                    fout:write(string.format("%f %f %f\n", lon, lat, elev))
                    count = count + 1
                end
            end
            fout:close()
            fin:close()
            print(format("  -> converted %d GeoNames records to XYZ", count))
        end

        local function locate(extractdir, filename)
            local found = {}
            for _, p in ipairs(os.filedirs(path.join(extractdir, "**"))) do
                if path.filename(p) == filename then
                    table.insert(found, p)
                end
            end
            return #found > 0 and found[1] or nil
        end

        -- Returns the path of a successfully downloaded file, or nil.
        local function download(url)
            -- Keep the source basename so utils.archive can infer the format
            -- from a proper .tar.gz / .zip / .laz extension.
            local candidate = path.join(tmp_root, string.match(url, "[^/]+$"))
            os.rm(candidate)
            try {
                function()
                    http.download(url, candidate)
                end
            }
            if os.isfile(candidate) and os.filesize(candidate) > 4096 then
                -- Files below 4KB are treated as failures: they are typically
                -- Git-LFS pointers or HTML error pages rather than real data.
                return candidate
            end
            os.rm(candidate)
            return nil
        end

        -- Returns true on success or benign skip; false marks the dataset as failed.
        -- Each entry in spec.urls can be a plain URL string or {url=..., keep=...};
        -- the per-entry `keep` is needed when mirrors package the same cloud under
        -- different filenames (e.g. bunny.ply.gz vs bunny.tar.gz).
        local function fetch_one(spec)
            local dst = path.join(datasets_root, spec.out)

            if os.isfile(dst) then
                print(format("[skip] %-8s (%s already present)", spec.name, spec.out))
                return true
            end

            print(format("[fetch] %s ...", spec.name))
            os.mkdir(tmp_root)

            for _, entry in ipairs(spec.urls) do
                local url = type(entry) == "table" and entry.url or entry
                local keep = type(entry) == "table" and entry.keep or spec.keep
                local raw = download(url)
                if raw then
                    if spec.archive then
                        local extractdir = path.join(tmp_root, "extracted")
                        os.rm(extractdir)
                        local extracted = try {
                            function()
                                archive.extract(raw, extractdir)
                                return true
                            end,
                            catch {
                                function (errors)
                                    return false
                                end
                            }
                        }
                        local inner = extracted and locate(extractdir, keep) or nil
                        if inner then
                            if spec.geonames then
                                geonames_to_xyz(inner, dst)
                            else
                                os.cp(inner, dst)
                            end
                            os.rm(extractdir)
                            os.rm(raw)
                            print(format("[ok]   %-8s -> %s", spec.name, dst))
                            return true
                        end
                        print(format("[warn] %s: %s not found after extracting %s; trying next mirror",
                                     spec.name, keep, url))
                        os.rm(extractdir)
                    else
                        os.mv(raw, dst)
                        print(format("[ok]   %-8s -> %s", spec.name, dst))
                        return true
                    end
                    os.rm(raw)
                else
                    print(format("[warn] could not download %s from %s; trying next mirror",
                                 spec.name, url))
                end
            end

            print(format("[warn] could not download %s; skipping (all mirrors failed)", spec.name))
            return false
        end

        os.mkdir(datasets_root)

        local failures = {}
        for _, spec in ipairs(manifest) do
            if not fetch_one(spec) then
                table.insert(failures, spec.name)
            end
        end

        os.rm(tmp_root)

        if #failures > 0 then
            print(format("\nDone with %d failure(s): %s", #failures, table.concat(failures, ", ")))
            print("Re-run `xmake run fetch-datasets` to retry the missing ones.")
        else
            print("\nAll datasets ready under " .. datasets_root)
            print("Now run: xmake run benchmarks.comparative")
            print("Autzen demo (needs --with_demo): xmake run laz2bin datasets/autzen.laz && xmake run render.autzen")
        end
    end)
target_end()

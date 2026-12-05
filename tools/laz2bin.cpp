// Only ever needed to support some benchmarks and visualization demos.
// Convert a LAS/LAZ file to a raw float32 XYZ .bin (12 bytes/point), capped at MAX.
#include <LASlib/lasreader.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <input.laz> [output.bin] [max_points]\n", argv[0]);
        std::fprintf(stderr, "  output.bin defaults to the input path with a .bin extension.\n");
        return 1;
    }
    const size_t MAX = argc > 3 ? strtoull(argv[3], nullptr, 10) : 5000000;
    if (MAX == 0) {
        std::fprintf(stderr, "max_points must be greater than zero\n");
        return 1;
    }

    // Keep the converted preview next to its source unless the caller says otherwise.
    std::string out_path;
    if (argc > 2) {
        out_path = argv[2];
    } else {
        out_path = argv[1];
        const auto slash = out_path.find_last_of("/\\");
        const auto dot = out_path.find_last_of('.');
        if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
            out_path.erase(dot);
        }
        out_path += ".bin";
    }

    const std::filesystem::path out_file(out_path);
    std::error_code ec;
    if (out_file.has_parent_path()) {
        std::filesystem::create_directories(out_file.parent_path(), ec);
    }

    LASreadOpener opener;
    opener.set_file_name(argv[1]);
    LASreader* reader = opener.open();
    if (!reader) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }

    FILE* out = std::fopen(out_path.c_str(), "wb");
    if (!out) {
        std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
        reader->close();
        delete reader;
        return 1;
    }

    // deterministic stride subsample so we keep <= MAX points evenly spread
    const long long total = static_cast<long long>(reader->header.number_of_point_records);
    const double stride = total > 0 ? static_cast<double>(total) / static_cast<double>(MAX) : 1.0;
    size_t kept = 0;
    for (long long i = 0; i < total && kept < MAX; ++i) {
        reader->read_point();
        const long long want = static_cast<long long>(static_cast<double>(kept) * stride);
        if (i < want) continue;
        const LASpoint& p = reader->point;
        float f[3] = { static_cast<float>(p.get_x()),
                       static_cast<float>(p.get_y()),
                       static_cast<float>(p.get_z()) };
        std::fwrite(f, sizeof(float), 3, out);
        ++kept;
    }
    reader->close();
    delete reader;
    std::fclose(out);
    std::printf("wrote %zu points -> %s\n", kept, out_path.c_str());
    return 0;
}

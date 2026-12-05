Anbernic RG DS (RK3566, 4x Cortex-A55), 2.9 GiB RAM, Linux 7.1.8-edge-rockchip64.

Just one point I really have to to make: using `-mcpu=cortex_a55` via clang 21 resulted in worse performance in the SIMD kernels if compared to the default baseline for that platform. Like, a lot worse.  

GCC on the other hand is fine (`cortex-a55+crc+crypto`). However, 14.2 was used in place of 16.x employed everywhere else.  
Debian repos for armbian do not ship the latest and greatest versions :D.  

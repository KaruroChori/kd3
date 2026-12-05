// Example on how to use the library via its C interface.
// Btw, this is C23, so if you see strange things like `auto` or `constexpr`
// this is why.

// If you don't plan on linking with the default build shipped with kd3, uncomment this.
//#define KD3_CXX_IMPL

// Default values for the macro config flags are used in here.

#include <kd3/kd3-c.h>

#include <stdio.h>

int main(){
    /* Example with three points – expand the list for as many as you need */
    constexpr kd3_point_t points[] = {
        /* point 0 */ { .coords = {0.0f, 0.0f, 0.0f}, .payload_id = 0 },
        /* point 1 */ { .coords = {1.0f, 2.5f, -3.0f}, .payload_id = 1 },
        /* point 2 */ { .coords = {4.2f, -1.0f, 0.0f}, .payload_id = 2 }
        /* … add further entries … */
    };

    kd3_error_t error=0;
    auto tree = kd3_tree_create(points, sizeof(points)/sizeof(kd3_point_t), &error);
    if(error==0){
        kd3_knn_result_t storage[3];
        const float point[3] = {100,2,0};
        size_t items = 3;
        kd3_error_t found = kd3_tree_query_knn(tree, point, storage, &items);
        //Yeah yeah, error handling. This is just a demo.
        for(int i=0;i<items;i++){
            auto point = points[storage[i].payload_id].coords;
            printf("(%f,%f,%f)\n", point[0],point[1],point[2]);
        }

        kd3_tree_destroy(tree);
    }

    return 0;
}
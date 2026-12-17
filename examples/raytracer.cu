// A small path tracer in plain CUDA: spheres on a checkered floor, soft light, mirrors and glass.
// Usage: raytracer [output.bmp] [samples per pixel]
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HD __host__ __device__ inline
HD float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
HD float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
HD float3 operator*(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
HD float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
HD float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD float3 cross(float3 a, float3 b) { return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
HD float3 normalize(float3 v) { return v * (1.0f / sqrtf(dot(v, v))); }
HD float3 reflect(float3 v, float3 n) { return v - n * (2 * dot(v, n)); }

enum Material { kMatte, kMirror, kGlass, kLamp };
struct Sphere { float3 center; float radius; float3 color; Material material; };
struct Camera { float3 eye, forward, right, up; float zoom; };
struct Ray { float3 from, dir; };
struct Hit { float t; float3 normal, color; Material material; };

__constant__ Camera camera;

// one random number generator per pixel and sample
struct Random {
    unsigned state;
    __device__ explicit Random(unsigned seed) : state(seed * 747796405u + 2891336453u) {}
    __device__ float next() {
        state = state * 747796405u + 2891336453u;
        unsigned w = ((state >> ((state >> 28) + 4)) ^ state) * 277803737u;
        return ((w >> 22) ^ w) * 0x1p-32f;
    }
    __device__ float3 on_sphere() {
        float z = 1 - 2 * next(), r = sqrtf(fmaxf(0.0f, 1 - z * z)), s, c;
        sincosf(6.2831853f * next(), &s, &c);
        return make_float3(r * c, r * s, z);
    }
};

__device__ bool intersect(const Sphere* spheres, int count, const Ray& ray, Hit& hit) {
    hit.t = 1e20f;
    for (int i = 0; i < count; ++i) {
        const Sphere& s = spheres[i];
        float3 oc = ray.from - s.center;
        float b = dot(oc, ray.dir), d = b * b - dot(oc, oc) + s.radius * s.radius;
        if (d < 0) continue;
        float root = sqrtf(d), t = -b - root;
        if (t < 1e-3f) t = -b + root;
        if (t < 1e-3f || t >= hit.t) continue;
        hit.t = t;
        hit.normal = (ray.from + ray.dir * t - s.center) * (1 / s.radius);
        hit.color = s.color;
        hit.material = s.material;
    }
    float t = -ray.from.y / ray.dir.y;                       // the floor
    if (t > 1e-3f && t < hit.t) {
        float3 p = ray.from + ray.dir * t;
        bool dark = ((int)floorf(p.x) + (int)floorf(p.z)) & 1;
        hit.t = t;
        hit.normal = make_float3(0, 1, 0);
        hit.color = dark ? make_float3(0.12f, 0.13f, 0.16f) : make_float3(0.75f, 0.73f, 0.7f);
        hit.material = kMatte;
    }
    return hit.t < 1e19f;
}

__device__ float3 trace(const Sphere* spheres, int count, Ray ray, Random& rnd) {
    float3 light = make_float3(0, 0, 0), path = make_float3(1, 1, 1);
    for (int bounce = 0; bounce < 8; ++bounce) {
        Hit hit;
        if (!intersect(spheres, count, ray, hit)) {
            float h = 0.5f * (ray.dir.y + 1);
            return light + path * (make_float3(0.9f, 0.75f, 0.6f) * (1 - h) + make_float3(0.25f, 0.45f, 0.85f) * h) * 0.55f;
        }
        float3 p = ray.from + ray.dir * hit.t;
        if (hit.material == kLamp) return light + path * hit.color;
        path = path * hit.color;
        if (hit.material == kMirror) {
            ray.dir = normalize(reflect(ray.dir, hit.normal) + rnd.on_sphere() * 0.02f);
        } else if (hit.material == kGlass) {
            float cosine = dot(ray.dir, hit.normal);
            float3 n = cosine < 0 ? hit.normal : hit.normal * -1;
            float ratio = cosine < 0 ? 1 / 1.5f : 1.5f, c = fabsf(cosine), k = 1 - ratio * ratio * (1 - c * c);
            float f = 0.04f + 0.96f * powf(1 - c, 5.0f);
            if (k < 0 || rnd.next() < f) ray.dir = reflect(ray.dir, n);
            else ray.dir = normalize(ray.dir * ratio + n * (ratio * c - sqrtf(k)));
        } else {
            ray.dir = normalize(hit.normal + rnd.on_sphere() * 0.999f);
        }
        ray.from = p;
        if (bounce > 3) {                                    // end dim paths early, without bias
            float keep = fmaxf(path.x, fmaxf(path.y, path.z));
            if (rnd.next() > keep) return light;
            path = path * (1 / keep);
        }
    }
    return light;
}

__global__ void render(const Sphere* spheres, int count, float4* sum, int width, int height, int sample) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    Random rnd((y * width + x) * 9781u + sample * 6271u);
    float u = (2 * (x + rnd.next()) - width) / height, v = (height - 2 * (y + rnd.next())) / height;
    Ray ray = {camera.eye, normalize(camera.forward * camera.zoom + camera.right * u + camera.up * v)};
    float3 c = trace(spheres, count, ray, rnd);
    sum[y * width + x].x += c.x; sum[y * width + x].y += c.y; sum[y * width + x].z += c.z;
}

__global__ void develop(const float4* sum, uchar4* image, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float3 c = make_float3(sum[i].x, sum[i].y, sum[i].z) * scale;
    c = make_float3(c.x / (1 + c.x), c.y / (1 + c.y), c.z / (1 + c.z)) * 1.25f;   // highlights roll off
    image[i] = make_uchar4(255 * powf(fminf(c.z, 1.f), 1 / 2.2f), 255 * powf(fminf(c.y, 1.f), 1 / 2.2f), 255 * powf(fminf(c.x, 1.f), 1 / 2.2f), 255);
}

static void save_bmp(const char* path, const std::vector<uchar4>& px, int w, int h) {
    unsigned char head[54] = {'B', 'M'};
    auto put = [&](int at, int v) { for (int i = 0; i < 4; ++i) head[at + i] = v >> (8 * i); };
    put(2, 54 + w * h * 4); put(10, 54); put(14, 40); put(18, w); put(22, -h); head[26] = 1; head[28] = 32;
    FILE* f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    fwrite(head, 1, 54, f); fwrite(px.data(), 4, px.size(), f); fclose(f);
}

int main(int argc, char** argv) {
    const int w = 1280, h = 640, samples = argc > 2 ? atoi(argv[2]) : 400;
    std::vector<Sphere> scene = {
        {make_float3(-2.3f, 1, 0.4f), 1, make_float3(0.95f, 0.95f, 0.95f), kMirror}, {make_float3(0, 1, 0), 1, make_float3(0.98f, 1, 0.99f), kGlass},
        {make_float3(2.3f, 1, -0.4f), 1, make_float3(0.85f, 0.25f, 0.15f), kMatte},  {make_float3(-4, 7, 5), 1.6f, make_float3(22, 18, 13), kLamp},
    };
    srand(4);
    for (int i = 0; i < 60; ++i) {
        float r = 0.14f + 0.16f * rand() / RAND_MAX, x = -6 + 12.0f * rand() / RAND_MAX, z = -3 + 7.0f * rand() / RAND_MAX;
        bool clear = true;
        for (const Sphere& s : scene) { float dx = x - s.center.x, dz = z - s.center.z, d = r + (s.radius > 1.5f ? 0 : s.radius); if (dx * dx + dz * dz < d * d) clear = false; }
        if (!clear) continue;
        float a = (float)rand() / RAND_MAX, b = (float)rand() / RAND_MAX;
        scene.push_back({make_float3(x, r, z), r, make_float3(0.25f + 0.7f * a, 0.25f + 0.6f * b, 0.95f - 0.6f * a), i % 5 == 0 ? kMirror : i % 7 == 0 ? kGlass : kMatte});
    }
    Camera cam;
    cam.eye = make_float3(0.6f, 2.1f, 7.5f);
    cam.forward = normalize(make_float3(0, 0.85f, 0) - cam.eye);
    cam.right = normalize(cross(cam.forward, make_float3(0, 1, 0)));
    cam.up = cross(cam.right, cam.forward);
    cam.zoom = 2.6f;
    cudaMemcpyToSymbol(camera, &cam, sizeof cam);

    Sphere* spheres; float4* sum; uchar4* image;
    cudaMalloc((void**)&spheres, scene.size() * sizeof(Sphere));
    cudaMalloc((void**)&sum, w * h * sizeof(float4));
    cudaMalloc((void**)&image, w * h * sizeof(uchar4));
    cudaMemcpy(spheres, scene.data(), scene.size() * sizeof(Sphere), cudaMemcpyHostToDevice);
    cudaMemset(sum, 0, w * h * sizeof(float4));

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int s = 0; s < samples; ++s) render<<<dim3((w + 15) / 16, (h + 15) / 16), dim3(16, 16)>>>(spheres, (int)scene.size(), sum, w, h, s);
    develop<<<(w * h + 255) / 256, 256>>>(sum, image, w * h, 1.0f / samples);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    std::vector<uchar4> px(w * h);
    cudaMemcpy(px.data(), image, w * h * sizeof(uchar4), cudaMemcpyDeviceToHost);
    if (cudaError_t e = cudaGetLastError()) { printf("%s\n", cudaGetErrorString(e)); return 1; }
    const char* path = argc > 1 ? argv[1] : "raytracer.bmp";
    save_bmp(path, px, w, h);
    printf("%dx%d, %d samples per pixel, %.0f ms, %.0f million paths per second: %s\n", w, h, samples, ms, w * (double)h * samples / ms / 1e3, path);
    return 0;
}

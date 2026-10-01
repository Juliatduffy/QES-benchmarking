// Compare float fields of two QES NetCDF outputs.
//   Usage: ncdiff_fields ref.nc test.nc [var ...]      (default vars: u v w)
// Per variable: bitwise-identical verdict, #differing elements, max ULP distance,
// max |diff|, relative L2 and Linf errors, and each field's L2 norm.
// Exit status: 0 = every compared variable bitwise identical, 1 = some differ, 2 = error.
#include <netcdf.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(int status, const char *what)
{
  if (status != NC_NOERR) {
    std::fprintf(stderr, "netcdf error (%s): %s\n", what, nc_strerror(status));
    std::exit(2);
  }
}

static std::vector<float> readVar(int ncid, const char *name)
{
  int varid, ndims;
  check(nc_inq_varid(ncid, name, &varid), name);
  check(nc_inq_varndims(ncid, varid, &ndims), name);
  std::vector<int> dimids(ndims);
  check(nc_inq_vardimid(ncid, varid, dimids.data()), name);
  size_t count = 1;
  for (int d : dimids) {
    size_t len;
    check(nc_inq_dimlen(ncid, d, &len), name);
    count *= len;
  }
  std::vector<float> data(count);
  check(nc_get_var_float(ncid, varid, data.data()), name);
  return data;
}

// Map float bits to a monotonically ordered integer so ULP distance is a subtraction.
static int64_t orderedBits(float x)
{
  int32_t i;
  std::memcpy(&i, &x, sizeof i);
  return i < 0 ? (int64_t)INT32_MIN - i : i;
}

int main(int argc, char *argv[])
{
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s ref.nc test.nc [var ...]\n", argv[0]);
    return 2;
  }
  std::vector<const char *> vars;
  for (int a = 3; a < argc; ++a) vars.push_back(argv[a]);
  if (vars.empty()) vars = { "u", "v", "w" };

  int ref, test;
  check(nc_open(argv[1], NC_NOWRITE, &ref), argv[1]);
  check(nc_open(argv[2], NC_NOWRITE, &test), argv[2]);

  bool allIdentical = true;
  std::printf("%-6s %12s %10s %8s %12s %12s %12s %14s %14s\n",
              "var", "n", "ndiff", "maxULP", "max|diff|", "relL2", "relLinf", "L2(ref)", "L2(test)");
  for (const char *name : vars) {
    std::vector<float> a = readVar(ref, name), b = readVar(test, name);
    if (a.size() != b.size()) {
      std::printf("%-6s size mismatch: %zu vs %zu\n", name, a.size(), b.size());
      allIdentical = false;
      continue;
    }
    size_t ndiff = 0, nnan = 0;
    int64_t maxUlp = 0;
    double maxAbs = 0, maxRef = 0, sumA = 0, sumB = 0, sumD = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
        ++ndiff;
        int64_t ulp = std::llabs(orderedBits(a[i]) - orderedBits(b[i]));
        if (ulp > maxUlp) maxUlp = ulp;
      }
      if (std::isnan(a[i]) || std::isnan(b[i])) {
        ++nnan;
        continue;
      }
      double d = (double)a[i] - (double)b[i];
      maxAbs = std::fmax(maxAbs, std::fabs(d));
      maxRef = std::fmax(maxRef, std::fabs((double)a[i]));
      sumA += (double)a[i] * a[i];
      sumB += (double)b[i] * b[i];
      sumD += d * d;
    }
    double l2a = std::sqrt(sumA), l2b = std::sqrt(sumB);
    std::printf("%-6s %12zu %10zu %8lld %12.4e %12.4e %12.4e %14.8e %14.8e%s\n",
                name, a.size(), ndiff, (long long)maxUlp, maxAbs,
                l2a > 0 ? std::sqrt(sumD) / l2a : 0.0, maxRef > 0 ? maxAbs / maxRef : 0.0,
                l2a, l2b, nnan ? "  (NaNs skipped in norms)" : "");
    if (ndiff) allIdentical = false;
  }
  nc_close(ref);
  nc_close(test);
  std::printf("VERDICT: %s\n", allIdentical ? "BITWISE IDENTICAL" : "DIFFERENT");
  return allIdentical ? 0 : 1;
}

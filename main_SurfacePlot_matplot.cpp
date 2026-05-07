#include <Eigen/Dense>
#include <matplot/matplot.h>

#include "pocketfft_hdronly.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if defined(__APPLE__) || defined(__unix__)
#include <termios.h>
#include <unistd.h>
#endif

namespace
{
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kGravity = 9.81;

    using MatrixXdR = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using MatrixXcdR = Eigen::Matrix<std::complex<double>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    struct Grid2D
    {
        int n = 0;
        double lengthMeters = 0.0;
        double dx = 0.0;
        std::vector<double> x;
        std::vector<double> y;
        std::vector<double> kx;
        std::vector<double> ky;
    };

    struct DynamicSeaSpectrum
    {
        Grid2D grid;
        MatrixXcdR h0;
        double windSpeed = 0.0;
        double windDir = 0.0;
    };

    struct SeaSurfaceField
    {
        Grid2D grid;
        MatrixXdR eta;
        double windSpeed = 0.0;
        double windDir = 0.0;
    };

    struct WaveStats
    {
        double mean = 0.0;
        double stddev = 0.0;
        double min = 0.0;
        double max = 0.0;
        double hsFourSigma = 0.0;
        double hsRangeEstimate = 0.0;
        double mss = 0.0;
        double mssX = 0.0;
        double mssY = 0.0;
    };

    Grid2D makeGrid(int n, double lengthMeters)
    {
        Grid2D grid;
        grid.n = n;
        grid.lengthMeters = lengthMeters;
        grid.dx = lengthMeters / n;
        grid.x.resize(n);
        grid.y.resize(n);
        grid.kx.resize(n);
        grid.ky.resize(n);

        for (int i = 0; i < n; ++i)
        {
            const int kIndex = (i <= n / 2) ? i : i - n;
            grid.x[i] = -lengthMeters / 2.0 + i * grid.dx;
            grid.y[i] = -lengthMeters / 2.0 + i * grid.dx;
            grid.kx[i] = 2.0 * kPi * kIndex / lengthMeters;
            grid.ky[i] = 2.0 * kPi * kIndex / lengthMeters;
        }

        return grid;
    }

    MatrixXcdR inverseFft2(const MatrixXcdR &spectrum)
    {
        MatrixXcdR out(spectrum.rows(), spectrum.cols());
        const pocketfft::detail::shape_t shape = {
            static_cast<size_t>(spectrum.rows()),
            static_cast<size_t>(spectrum.cols()),
        };
        const pocketfft::detail::stride_t strides = {
            static_cast<std::ptrdiff_t>(spectrum.cols() * sizeof(std::complex<double>)),
            static_cast<std::ptrdiff_t>(sizeof(std::complex<double>)),
        };
        const pocketfft::detail::shape_t axes = {0, 1};
        const double scale = 1.0 / static_cast<double>(spectrum.size());

        pocketfft::detail::c2c(shape, strides, strides, axes, false, spectrum.data(), out.data(), scale);
        return out;
    }

    double elfouhailySpectrum2D(double kx, double ky, double windSpeed, double windDir)
    {
        const double k = std::hypot(kx, ky);
        if (k < 1.0e-8)
        {
            return 0.0;
        }

        constexpr double km = 370.0;
        constexpr double cm = 0.23;
        constexpr double omega = 0.84;

        const double cp = windSpeed / omega;
        const double kp = kGravity / (cp * cp);
        const double c = std::sqrt((kGravity / k) * (1.0 + (k * k) / (km * km)));
        const double cd = (0.8 + 0.065 * windSpeed) * 1.0e-3;
        const double uStar = std::sqrt(cd) * windSpeed;

        const double alphaP = 0.006 * std::sqrt(omega);
        const double alphaM = (uStar <= cm)
                                  ? 0.01 * (1.0 + std::log(std::max(uStar / cm, 1.0e-12)))
                                  : 0.01 * (1.0 + 3.0 * std::log(uStar / cm));

        const double sigma = 0.08 * (1.0 + 4.0 / std::pow(omega, 3.0));
        const double gamma = (omega <= 1.0) ? 1.7 : 1.7 + 6.0 * std::log10(omega);
        const double sqrtKRatio = std::sqrt(k / kp);
        const double gammaExponent = std::exp(-std::pow(sqrtKRatio - 1.0, 2.0) / (2.0 * sigma * sigma));
        const double jonswap = std::exp(std::log(gamma) * gammaExponent);
        const double lpm = std::exp(-1.25 * std::pow(kp / k, 2.0));
        const double fp = lpm * jonswap * std::exp(-(omega / std::sqrt(10.0)) * (sqrtKRatio - 1.0));
        const double fm = lpm * jonswap * std::exp(-0.25 * std::pow(k / km - 1.0, 2.0));

        const double bl = 0.5 * alphaP * (cp / c) * fp;
        const double bh = 0.5 * alphaM * (cm / c) * fm;
        const double omnidirectional = (bl + bh) / std::pow(k, 3.0);

        const double phi = std::atan2(ky, kx) - windDir;
        const double spreadStrength = std::tanh(
            0.173 + 4.0 * std::pow(c / cp, 2.5) + 0.565 * uStar * std::pow(cm / c, 2.5));
        const double directional = std::max(0.0, (1.0 + spreadStrength * std::cos(2.0 * phi)) / (2.0 * kPi));

        return omnidirectional * directional / k;
    }

    DynamicSeaSpectrum createDynamicSeaSpectrum(const Grid2D &grid, double windSpeed, double windDir, unsigned seed)
    {
        DynamicSeaSpectrum spectrum;
        spectrum.grid = grid;
        spectrum.windSpeed = windSpeed;
        spectrum.windDir = windDir;
        spectrum.h0 = MatrixXcdR::Zero(grid.n, grid.n);

        std::mt19937 rng(seed);
        std::normal_distribution<double> normal(0.0, 1.0);
        const double dk = 2.0 * kPi / grid.lengthMeters;
        const double fftScale = static_cast<double>(grid.n * grid.n);

        for (int r = 0; r < grid.n; ++r)
        {
            for (int c = 0; c < grid.n; ++c)
            {
                const double p = elfouhailySpectrum2D(grid.kx[c], grid.ky[r], windSpeed, windDir);
                const double amp = fftScale * std::sqrt(std::max(0.0, p) * dk * dk / 2.0);
                spectrum.h0(r, c) = {normal(rng) * amp, normal(rng) * amp};
            }
        }
        spectrum.h0(0, 0) = {0.0, 0.0};
        return spectrum;
    }

    SeaSurfaceField seaSurfaceHeightAtTime(const DynamicSeaSpectrum &dynamicSpectrum, double timeSeconds)
    {
        const int n = dynamicSpectrum.grid.n;
        MatrixXcdR h = MatrixXcdR::Zero(n, n);
        constexpr double km = 370.0;

        for (int r = 0; r < n; ++r)
        {
            for (int c = 0; c < n; ++c)
            {
                const double kx = dynamicSpectrum.grid.kx[c];
                const double ky = dynamicSpectrum.grid.ky[r];
                const double k = std::hypot(kx, ky);
                if (k < 1.0e-8)
                {
                    continue;
                }

                const int mirrorR = (n - r) % n;
                const int mirrorC = (n - c) % n;
                const double omega = std::sqrt(kGravity * k * (1.0 + (k * k) / (km * km)));
                const std::complex<double> phaseForward(std::cos(omega * timeSeconds), std::sin(omega * timeSeconds));
                const std::complex<double> phaseBackward(std::cos(omega * timeSeconds), -std::sin(omega * timeSeconds));
                h(r, c) = dynamicSpectrum.h0(r, c) * phaseForward +
                          std::conj(dynamicSpectrum.h0(mirrorR, mirrorC)) * phaseBackward;
            }
        }

        SeaSurfaceField sea;
        sea.grid = dynamicSpectrum.grid;
        sea.windSpeed = dynamicSpectrum.windSpeed;
        sea.windDir = dynamicSpectrum.windDir;
        sea.eta = inverseFft2(h).real();
        sea.eta.array() -= sea.eta.mean();
        return sea;
    }

    WaveStats calculateStats(const SeaSurfaceField &sea)
    {
        WaveStats stats;
        stats.mean = sea.eta.mean();
        const MatrixXdR centered = sea.eta.array() - stats.mean;
        stats.stddev = std::sqrt(centered.array().square().mean());
        stats.min = sea.eta.minCoeff();
        stats.max = sea.eta.maxCoeff();
        stats.hsFourSigma = 4.0 * stats.stddev;
        stats.hsRangeEstimate = (stats.max - stats.min) / 3.0;

        double sumX = 0.0;
        double sumY = 0.0;
        const int n = sea.grid.n;
        for (int r = 0; r < n; ++r)
        {
            const int rPrev = (r + n - 1) % n;
            const int rNext = (r + 1) % n;
            for (int c = 0; c < n; ++c)
            {
                const int cPrev = (c + n - 1) % n;
                const int cNext = (c + 1) % n;
                const double dzdx = (sea.eta(r, cNext) - sea.eta(r, cPrev)) / (2.0 * sea.grid.dx);
                const double dzdy = (sea.eta(rNext, c) - sea.eta(rPrev, c)) / (2.0 * sea.grid.dx);
                sumX += dzdx * dzdx;
                sumY += dzdy * dzdy;
            }
        }

        const double count = static_cast<double>(n * n);
        stats.mssX = sumX / count;
        stats.mssY = sumY / count;
        stats.mss = stats.mssX + stats.mssY;
        return stats;
    }

    std::vector<std::vector<double>> toVectors(const MatrixXdR &matrix, int step = 1)
    {
        std::vector<std::vector<double>> out;
        for (int r = 0; r < matrix.rows(); r += step)
        {
            std::vector<double> row;
            for (int c = 0; c < matrix.cols(); c += step)
            {
                row.push_back(matrix(r, c));
            }
            out.push_back(std::move(row));
        }
        return out;
    }

    std::vector<double> decimate(const std::vector<double> &values, int step)
    {
        std::vector<double> out;
        for (size_t i = 0; i < values.size(); i += static_cast<size_t>(step))
        {
            out.push_back(values[i]);
        }
        return out;
    }

    std::vector<std::vector<double>> repeatRows(const std::vector<double> &x, size_t rows)
    {
        return std::vector<std::vector<double>>(rows, x);
    }

    std::vector<std::vector<double>> repeatColumns(const std::vector<double> &y, size_t cols)
    {
        std::vector<std::vector<double>> out(y.size(), std::vector<double>(cols, 0.0));
        for (size_t r = 0; r < y.size(); ++r)
        {
            std::fill(out[r].begin(), out[r].end(), y[r]);
        }
        return out;
    }

    void waitForAnyKey()
    {
#if defined(__APPLE__) || defined(__unix__)
        termios oldSettings{};
        termios newSettings{};
        tcgetattr(STDIN_FILENO, &oldSettings);
        newSettings = oldSettings;
        newSettings.c_lflag &= static_cast<unsigned>(~(ICANON | ECHO));
        tcsetattr(STDIN_FILENO, TCSANOW, &newSettings);
        char ch = 0;
        (void)::read(STDIN_FILENO, &ch, 1);
        tcsetattr(STDIN_FILENO, TCSANOW, &oldSettings);
#else
        std::cin.get();
#endif
    }

    void saveSurfacePlot(const SeaSurfaceField &sea, const std::string &filename)
    {
        using namespace matplot;

        const int step = 4;
        const std::vector<double> x = decimate(sea.grid.x, step);
        const std::vector<double> y = decimate(sea.grid.y, step);
        const auto z = toVectors(sea.eta, step);
        auto fig = figure(false);
        fig->size(1500, 850);
        auto ax = fig->current_axes();
        surf(ax, repeatRows(x, y.size()), repeatColumns(y, x.size()), z);
        title(ax, "Sea Surface Elevations");
        colorbar(ax);
        view(ax, -37.5, 30.0);
        ax->axis(false);
        fig->backend()->output(filename, "pngcairo");
        fig->draw();
    }

    void saveHeightMap(const SeaSurfaceField &sea, const std::string &filename)
    {
        using namespace matplot;

        auto fig = figure(false);
        fig->size(990, 1005);
        auto ax = fig->current_axes();
        ax->image(sea.grid.x.front(), sea.grid.x.back(), sea.grid.y.front(), sea.grid.y.back(), toVectors(sea.eta), true);
        title(ax, "Sea Surface Height Map");
        xlabel(ax, "X (m)");
        ylabel(ax, "Y (m)");
        colorbar(ax);
        axis(ax, equal);
        fig->backend()->output(filename, "pngcairo");
        fig->draw();
    }

    void saveMotionFrames(const DynamicSeaSpectrum &spectrum, const std::vector<double> &times)
    {
        using namespace matplot;

        for (size_t i = 0; i < times.size(); ++i)
        {
            const SeaSurfaceField sea = seaSurfaceHeightAtTime(spectrum, times[i]);
            const std::vector<double> x = decimate(sea.grid.x, 8);
            const std::vector<double> y = decimate(sea.grid.y, 8);
            const auto z = toVectors(sea.eta, 8);
            auto fig = figure(false);
            fig->size(900, 480);
            auto ax = fig->current_axes();
            surf(ax, repeatRows(x, y.size()), repeatColumns(y, x.size()), z);
            title(ax, "Sea Surface Motion Plot");
            view(ax, -45.0, 12.0);
            colorbar(ax);
            std::ostringstream filename;
            filename << "sea_surface_motion_matplot_" << std::setw(3) << std::setfill('0') << i << ".png";
            fig->backend()->output(filename.str(), "pngcairo");
            fig->draw();
        }
    }

    void showPlotsUntilAnyKey(const SeaSurfaceField &sea)
    {
        using namespace matplot;

        const std::vector<double> x = decimate(sea.grid.x, 4);
        const std::vector<double> y = decimate(sea.grid.y, 4);
        const auto z = toVectors(sea.eta, 4);
        auto fig1 = figure(true);
        fig1->size(1500, 850);
        auto ax1 = fig1->current_axes();
        surf(ax1, repeatRows(x, y.size()), repeatColumns(y, x.size()), z);
        title(ax1, "Sea Surface Elevations");
        colorbar(ax1);
        view(ax1, -37.5, 30.0);
        ax1->axis(false);

        auto fig2 = figure(true);
        fig2->size(990, 1005);
        auto ax2 = fig2->current_axes();
        ax2->image(sea.grid.x.front(), sea.grid.x.back(), sea.grid.y.front(), sea.grid.y.back(), toVectors(sea.eta), true);
        title(ax2, "Sea Surface Height Map");
        xlabel(ax2, "X (m)");
        ylabel(ax2, "Y (m)");
        colorbar(ax2);
        axis(ax2, equal);

        show();
        std::cout << "Press any key in this terminal to exit.\n";
        waitForAnyKey();
    }
} // namespace

int main(int argc, char **argv)
{
    const bool showGui = !(argc > 1 && std::string(argv[1]) == "--no-gui");
    const double prf = 500000.0;
    const double lengthMeters = 100.0;
    const int n = 512;
    const double windSpeed = 5.0;
    const double windDir = 0.0;
    const unsigned seed = 2021;

    const Grid2D grid = makeGrid(n, lengthMeters);
    const DynamicSeaSpectrum dynamicSpectrum = createDynamicSeaSpectrum(grid, windSpeed, windDir, seed);
    const SeaSurfaceField sea = seaSurfaceHeightAtTime(dynamicSpectrum, 0.0);
    const WaveStats stats = calculateStats(sea);

    saveSurfacePlot(sea, "sea_surface_plot_matplot.png");
    saveHeightMap(sea, "sea_surface_heightmap_matplot.png");

    std::vector<double> motionPlotTime;
    for (double t = 0.0; t <= 10.0 + 1.0e-9; t += 0.5)
    {
        motionPlotTime.push_back(t);
    }
    saveMotionFrames(dynamicSpectrum, motionPlotTime);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Backend: Eigen matrices + PocketFFT inverse FFT + Matplot++ plotting\n";
    std::cout << "PRF: " << prf << " Hz\n";
    std::cout << "Grid: " << n << " x " << n << ", resolution: " << grid.dx << " m\n";
    std::cout << "Wind speed U: " << windSpeed << " m/s, direction: " << windDir << " rad\n";
    std::cout << "Mean elevation: " << stats.mean << " m, std: " << stats.stddev << " m\n";
    std::cout << "Hs 4*sigma: " << stats.hsFourSigma << " m, range/3 estimate: " << stats.hsRangeEstimate << " m\n";
    std::cout << "MSS total: " << stats.mss << ", along-x: " << stats.mssX << ", cross-y: " << stats.mssY << "\n";
    std::cout << "Wrote sea_surface_plot_matplot.png and sea_surface_heightmap_matplot.png\n";
    std::cout << "Wrote sea_surface_motion_matplot_000.png ... sea_surface_motion_matplot_020.png\n";

    if (showGui)
    {
        showPlotsUntilAnyKey(sea);
    }

    return 0;
}

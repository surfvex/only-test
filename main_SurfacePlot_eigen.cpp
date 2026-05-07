#include <Eigen/Dense>
#include <opencv2/opencv.hpp>

#include "pocketfft_hdronly.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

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

    struct SeaSurfaceField
    {
        Grid2D grid;
        MatrixXdR eta;
        double windSpeed = 0.0;
        double windDir = 0.0;
    };

    struct DynamicSeaSpectrum
    {
        Grid2D grid;
        MatrixXcdR h0;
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
        double spectralVariance = 0.0;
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

    double discreteSpectralVariance(const Grid2D &grid, double windSpeed, double windDir)
    {
        const double dk = 2.0 * kPi / grid.lengthMeters;
        double sum = 0.0;
        for (int r = 0; r < grid.n; ++r)
        {
            for (int c = 0; c < grid.n; ++c)
            {
                sum += elfouhailySpectrum2D(grid.kx[c], grid.ky[r], windSpeed, windDir) * dk * dk;
            }
        }
        return sum;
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

        const MatrixXcdR spatial = inverseFft2(h);

        SeaSurfaceField sea;
        sea.grid = dynamicSpectrum.grid;
        sea.windSpeed = dynamicSpectrum.windSpeed;
        sea.windDir = dynamicSpectrum.windDir;
        sea.eta = spatial.real();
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
        stats.spectralVariance = discreteSpectralVariance(sea.grid, sea.windSpeed, sea.windDir);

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

    cv::Vec3d hsvToRgb(double h, double s, double v)
    {
        h = h - std::floor(h);
        const double c = v * s;
        const double hp = h * 6.0;
        const double x = c * (1.0 - std::abs(std::fmod(hp, 2.0) - 1.0));

        double r = 0.0;
        double g = 0.0;
        double b = 0.0;
        if (hp < 1.0)
        {
            r = c;
            g = x;
        }
        else if (hp < 2.0)
        {
            r = x;
            g = c;
        }
        else if (hp < 3.0)
        {
            g = c;
            b = x;
        }
        else if (hp < 4.0)
        {
            g = x;
            b = c;
        }
        else if (hp < 5.0)
        {
            r = x;
            b = c;
        }
        else
        {
            r = c;
            b = x;
        }

        const double m = v - c;
        return {r + m, g + m, b + m};
    }

    cv::Mat seaColorMap(int n)
    {
        std::array<cv::Vec3d, 3> anchors = {
            hsvToRgb(2.0 / 3.0, 1.0, 0.2),
            hsvToRgb(2.0 / 3.0, 1.0, 1.0),
            hsvToRgb(0.5, 1.0, 1.0),
        };

        cv::Mat lut(n, 1, CV_8UC3);
        for (int i = 0; i < n; ++i)
        {
            const double t = (n == 1) ? 0.0 : (2.0 * i) / (n - 1);
            const int idx = std::min(1, static_cast<int>(std::floor(t)));
            const double a = t - idx;
            const cv::Vec3d rgb = anchors[idx] * (1.0 - a) + anchors[idx + 1] * a;
            lut.at<cv::Vec3b>(i, 0) = cv::Vec3b(
                static_cast<uchar>(std::clamp(rgb[2] * 255.0, 0.0, 255.0)),
                static_cast<uchar>(std::clamp(rgb[1] * 255.0, 0.0, 255.0)),
                static_cast<uchar>(std::clamp(rgb[0] * 255.0, 0.0, 255.0)));
        }
        return lut;
    }

    cv::Mat toCvMat(const MatrixXdR &matrix)
    {
        cv::Mat out(matrix.rows(), matrix.cols(), CV_64F);
        for (int r = 0; r < matrix.rows(); ++r)
        {
            for (int c = 0; c < matrix.cols(); ++c)
            {
                out.at<double>(r, c) = matrix(r, c);
            }
        }
        return out;
    }

    cv::Mat colorizeElevation(const MatrixXdR &eta, double minC, double maxC)
    {
        cv::Mat z = toCvMat(eta);
        cv::Mat idx(z.size(), CV_8U);
        const double denom = std::max(maxC - minC, 1.0e-12);
        for (int r = 0; r < z.rows; ++r)
        {
            for (int c = 0; c < z.cols; ++c)
            {
                const double t = (z.at<double>(r, c) - minC) / denom;
                idx.at<uchar>(r, c) = static_cast<uchar>(std::clamp(std::round(t * 255.0), 0.0, 255.0));
            }
        }

        cv::Mat colored;
        cv::applyColorMap(idx, colored, seaColorMap(256));
        return colored;
    }

    cv::Mat makeHeightMapImage(const SeaSurfaceField &sea, const WaveStats &stats)
    {
        const double minC = -4.0 * stats.stddev;
        const double maxC = 4.0 * stats.stddev;
        cv::Mat colored = colorizeElevation(sea.eta, minC, maxC);
        cv::resize(colored, colored, cv::Size(900, 900), 0.0, 0.0, cv::INTER_CUBIC);

        cv::Mat canvas(colored.rows + 105, colored.cols + 90, CV_8UC3, cv::Scalar(255, 255, 255));
        colored.copyTo(canvas(cv::Rect(70, 35, colored.cols, colored.rows)));
        cv::rectangle(canvas, cv::Rect(70, 35, colored.cols, colored.rows), cv::Scalar(30, 30, 30), 1, cv::LINE_AA);
        cv::putText(canvas, "Sea Surface Height Map", cv::Point(280, 24), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(20, 20, 20), 2, cv::LINE_AA);
        cv::putText(canvas, "X (m)", cv::Point(470, canvas.rows - 18), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(30, 30, 30), 1, cv::LINE_AA);
        cv::putText(canvas, "Y (m)", cv::Point(8, 490), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(30, 30, 30), 1, cv::LINE_AA);
        return canvas;
    }

    cv::Point2d projectPoint(double x, double y, double z, double xyScale, double zScale, const cv::Point2d &center)
    {
        const double az = -37.5 * kPi / 180.0;
        const double el = 30.0 * kPi / 180.0;
        const double sx = (-std::sin(az) * x + std::cos(az) * y) * xyScale;
        const double sy = -std::sin(el) * (std::cos(az) * x + std::sin(az) * y) * xyScale - std::cos(el) * z * zScale;
        return center + cv::Point2d(sx, sy);
    }

    cv::Point2d projectMotionPoint(double x, double y, double z, double xyScale, double zScale, const cv::Point2d &center)
    {
        const double az = -45.0 * kPi / 180.0;
        const double el = 12.0 * kPi / 180.0;
        const double sx = (-std::sin(az) * x + std::cos(az) * y) * xyScale;
        const double sy = -std::sin(el) * (std::cos(az) * x + std::sin(az) * y) * xyScale - std::cos(el) * z * zScale;
        return center + cv::Point2d(sx, sy);
    }

    cv::Mat makeSurfacePlotImage(const SeaSurfaceField &sea, const WaveStats &stats)
    {
        const double minC = -4.0 * stats.stddev;
        const double maxC = 4.0 * stats.stddev;
        const cv::Mat colors = colorizeElevation(sea.eta, minC, maxC);

        const int width = 1500;
        const int height = 850;
        cv::Mat canvas(height, width, CV_8UC3, cv::Scalar(255, 255, 255));
        const cv::Point2d center(width * 0.40, height * 0.60);
        const double xyScale = 8.2;
        const double zlimMin = -15.0;
        const double zlimMax = 30.0;
        const double zScale = 360.0 / (zlimMax - zlimMin);
        const int step = 4;

        std::vector<std::pair<double, std::array<cv::Point, 4>>> quads;
        std::vector<cv::Scalar> quadColors;
        for (int r = 0; r < sea.eta.rows() - step; r += step)
        {
            for (int c = 0; c < sea.eta.cols() - step; c += step)
            {
                std::array<cv::Point, 4> poly;
                const std::array<std::pair<int, int>, 4> corners = {{{r, c}, {r, c + step}, {r + step, c + step}, {r + step, c}}};
                double depth = 0.0;
                for (int i = 0; i < 4; ++i)
                {
                    const int rr = corners[i].first;
                    const int cc = corners[i].second;
                    const double zView = std::clamp(sea.eta(rr, cc), zlimMin, zlimMax);
                    const cv::Point2d p = projectPoint(sea.grid.x[cc], sea.grid.y[rr], zView, xyScale, zScale, center);
                    poly[i] = cv::Point(cvRound(p.x), cvRound(p.y));
                    depth += sea.grid.x[cc] + sea.grid.y[rr];
                }
                quads.push_back({depth, poly});
                quadColors.push_back(colors.at<cv::Vec3b>(r, c));
            }
        }

        std::vector<int> order(quads.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b)
                  { return quads[a].first < quads[b].first; });

        for (int idx : order)
        {
            const auto &poly = quads[idx].second;
            const cv::Point pts[4] = {poly[0], poly[1], poly[2], poly[3]};
            cv::fillConvexPoly(canvas, pts, 4, quadColors[idx], cv::LINE_AA);
        }

        cv::putText(canvas, "Sea Surface Elevations", cv::Point(390, 42), cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(25, 25, 25), 2, cv::LINE_AA);
        cv::putText(canvas, "Elevations (m)", cv::Point(1320, 120), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(40, 40, 40), 1, cv::LINE_AA);

        const cv::Mat lut = seaColorMap(256);
        for (int i = 0; i < 256; ++i)
        {
            cv::Scalar color = lut.at<cv::Vec3b>(255 - i, 0);
            cv::rectangle(canvas, cv::Rect(1325, 140 + i * 2, 28, 2), color, cv::FILLED);
        }
        cv::rectangle(canvas, cv::Rect(1325, 140, 28, 512), cv::Scalar(40, 40, 40), 1, cv::LINE_AA);
        cv::putText(canvas, cv::format("%.2f", maxC), cv::Point(1360, 150), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(35, 35, 35), 1, cv::LINE_AA);
        cv::putText(canvas, cv::format("%.2f", minC), cv::Point(1360, 652), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(35, 35, 35), 1, cv::LINE_AA);
        return canvas;
    }

    cv::Mat makeSeaSurfaceMotionFrame(const SeaSurfaceField &sea, double minZ, double maxZ)
    {
        const cv::Mat colors = colorizeElevation(sea.eta, minZ, maxZ);
        const int width = 700;
        const int height = 300;
        cv::Mat canvas(height, width, CV_8UC3, cv::Scalar(255, 255, 255));

        const cv::Point2d center(width * 0.50, height * 0.49);
        const double xyScale = 3.0;
        const double zScale = 95.0 / std::max(maxZ - minZ, 1.0e-9);
        const int step = 4;

        std::vector<std::pair<double, std::array<cv::Point, 4>>> quads;
        std::vector<cv::Scalar> quadColors;
        for (int r = 0; r < sea.eta.rows() - step; r += step)
        {
            for (int c = 0; c < sea.eta.cols() - step; c += step)
            {
                std::array<cv::Point, 4> poly;
                const std::array<std::pair<int, int>, 4> corners = {{{r, c}, {r, c + step}, {r + step, c + step}, {r + step, c}}};
                double depth = 0.0;
                for (int i = 0; i < 4; ++i)
                {
                    const int rr = corners[i].first;
                    const int cc = corners[i].second;
                    const double zView = std::clamp(sea.eta(rr, cc), minZ, maxZ);
                    const cv::Point2d p = projectMotionPoint(sea.grid.x[cc], sea.grid.y[rr], zView, xyScale, zScale, center);
                    poly[i] = cv::Point(cvRound(p.x), cvRound(p.y));
                    depth += sea.grid.x[cc] + sea.grid.y[rr];
                }
                quads.push_back({depth, poly});
                quadColors.push_back(colors.at<cv::Vec3b>(r, c));
            }
        }

        std::vector<int> order(quads.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b)
                  { return quads[a].first < quads[b].first; });

        for (int idx : order)
        {
            const auto &poly = quads[idx].second;
            const cv::Point pts[4] = {poly[0], poly[1], poly[2], poly[3]};
            cv::fillConvexPoly(canvas, pts, 4, quadColors[idx], cv::LINE_AA);
        }

        cv::putText(canvas, "Sea Surface Motion Plot", cv::Point(210, 24), cv::FONT_HERSHEY_SIMPLEX, 0.62,
                    cv::Scalar(25, 25, 25), 1, cv::LINE_AA);

        const cv::Mat lut = seaColorMap(256);
        const int barX = 125;
        const int barY = 262;
        const int barW = 450;
        const int barH = 12;
        for (int i = 0; i < barW; ++i)
        {
            const int lutIdx = cvRound(255.0 * i / std::max(barW - 1, 1));
            cv::Scalar color = lut.at<cv::Vec3b>(lutIdx, 0);
            cv::line(canvas, cv::Point(barX + i, barY), cv::Point(barX + i, barY + barH), color, 1);
        }
        cv::rectangle(canvas, cv::Rect(barX, barY, barW, barH), cv::Scalar(45, 45, 45), 1, cv::LINE_AA);
        cv::putText(canvas, cv::format("%.2f", minZ), cv::Point(barX - 38, barY + 12),
                    cv::FONT_HERSHEY_SIMPLEX, 0.32, cv::Scalar(45, 45, 45), 1, cv::LINE_AA);
        cv::putText(canvas, cv::format("%.2f", maxZ), cv::Point(barX + barW + 8, barY + 12),
                    cv::FONT_HERSHEY_SIMPLEX, 0.32, cv::Scalar(45, 45, 45), 1, cv::LINE_AA);

        return canvas;
    }

    bool saveMotionGif(const std::vector<cv::Mat> &frames, const std::string &filename, int frameDurationMs)
    {
        if (frames.empty())
        {
            return false;
        }

        cv::Animation animation(0, cv::Scalar(255, 255, 255));
        animation.frames = frames;
        animation.durations.assign(frames.size(), frameDurationMs);
        return cv::imwriteanimation(filename, animation);
    }

    void showUntilAnyKey(const cv::Mat &surfacePlot, const cv::Mat &heightMap, const std::vector<cv::Mat> &motionFrames)
    {
        cv::imshow("Sea Surface Elevations Eigen", surfacePlot);
        cv::imshow("Sea Surface Height Map Eigen", heightMap);
        for (const cv::Mat &frame : motionFrames)
        {
            cv::imshow("Sea Surface Motion Plot Eigen", frame);
            const int key = cv::waitKey(100);
            if (key >= 0)
            {
                return;
            }
        }
        cv::waitKey(0);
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

    const cv::Mat surfacePlot = makeSurfacePlotImage(sea, stats);
    const cv::Mat heightMap = makeHeightMapImage(sea, stats);
    cv::imwrite("sea_surface_plot_eigen.png", surfacePlot);
    cv::imwrite("sea_surface_heightmap_eigen.png", heightMap);

    std::vector<double> motionPlotTime;
    for (double t = 0.0; t <= 10.0 + 1.0e-9; t += 0.5)
    {
        motionPlotTime.push_back(t);
    }

    const double minZ = -4.0 * stats.stddev;
    const double maxZ = 4.0 * stats.stddev;
    std::vector<cv::Mat> motionFrames;
    motionFrames.reserve(motionPlotTime.size());
    for (double t : motionPlotTime)
    {
        motionFrames.push_back(makeSeaSurfaceMotionFrame(seaSurfaceHeightAtTime(dynamicSpectrum, t), minZ, maxZ));
    }
    const bool wroteMotionGif = saveMotionGif(motionFrames, "sea_surface_motion_eigen.gif", 100);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Backend: Eigen matrices + PocketFFT inverse FFT";
#ifdef HAVE_MATPLOTCPP
    std::cout << " + Matplot++ available";
#else
    std::cout << " + OpenCV preview fallback";
#endif
    std::cout << "\n";
    std::cout << "PRF: " << prf << " Hz\n";
    std::cout << "Grid: " << n << " x " << n << ", resolution: " << grid.dx << " m\n";
    std::cout << "Wind speed U: " << windSpeed << " m/s, direction: " << windDir << " rad\n";
    std::cout << "Mean elevation: " << stats.mean << " m, std: " << stats.stddev << " m\n";
    std::cout << "Hs 4*sigma: " << stats.hsFourSigma << " m, range/3 estimate: " << stats.hsRangeEstimate << " m\n";
    std::cout << "Discrete spectral variance target: " << stats.spectralVariance << " m^2\n";
    std::cout << "Spatial variance: " << stats.stddev * stats.stddev << " m^2\n";
    std::cout << "MSS total: " << stats.mss << ", along-x: " << stats.mssX << ", cross-y: " << stats.mssY << "\n";
    std::cout << "Wrote sea_surface_plot_eigen.png and sea_surface_heightmap_eigen.png\n";
    std::cout << (wroteMotionGif ? "Wrote sea_surface_motion_eigen.gif\n" : "Failed to write sea_surface_motion_eigen.gif\n");

    if (showGui)
    {
        std::cout << "Showing images. Press any key in an image window to exit.\n";
        showUntilAnyKey(surfacePlot, heightMap, motionFrames);
    }

    return 0;
}

#include <opencv2/opencv.hpp>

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

    struct SeaSurface
    {
        std::vector<double> x;
        std::vector<double> y;
        cv::Mat z;      // CV_64F, rows are y, columns are x
        double U = 5.0; // wind speed, m/s
        double Udir = 0.0;
    };

    struct MssResult
    {
        double mss = 0.0;
        double mssa = 0.0;
        double mssc = 0.0;
    };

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

    double elfouhailySpectrum2D(double kx, double ky, double windSpeed, double windDir)
    {
        const double k = std::hypot(kx, ky);
        if (k < 1e-8)
        {
            return 0.0;
        }

        constexpr double km = 370.0;
        constexpr double cm = 0.23;
        constexpr double omega = 0.84; // fully developed sea, MATLAB seaSurface default Fetch = Inf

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

    SeaSurface generateSeaSurface(int n, double lengthMeters, double windSpeed, double windDir, unsigned seed)
    {
        SeaSurface sea;
        sea.U = windSpeed;
        sea.Udir = windDir;
        const double dx = lengthMeters / n;
        sea.x.resize(n);
        sea.y.resize(n);
        for (int i = 0; i < n; ++i)
        {
            sea.x[i] = -lengthMeters / 2.0 + i * dx;
            sea.y[i] = -lengthMeters / 2.0 + i * dx;
        }

        cv::Mat spectrum(n, n, CV_64FC2, cv::Scalar(0.0, 0.0));
        std::mt19937 rng(seed);
        std::normal_distribution<double> normal(0.0, 1.0);

        for (int row = 0; row < n; ++row)
        {
            const int kyIndex = (row <= n / 2) ? row : row - n;
            const double ky = 2.0 * kPi * kyIndex / lengthMeters;
            for (int col = 0; col < n; ++col)
            {
                const int kxIndex = (col <= n / 2) ? col : col - n;
                const double kx = 2.0 * kPi * kxIndex / lengthMeters;
                const double p = elfouhailySpectrum2D(kx, ky, windSpeed, windDir);
                const double dk = 2.0 * kPi / lengthMeters;
                const double amp = n * n * std::sqrt(std::max(0.0, p) * dk * dk / 2.0);
                spectrum.at<cv::Vec2d>(row, col) = cv::Vec2d(normal(rng) * amp, normal(rng) * amp);
            }
        }

        // Enforce conjugate symmetry so the inverse DFT is real-valued.
        for (int row = 0; row < n; ++row)
        {
            for (int col = 0; col < n; ++col)
            {
                const int mirrorRow = (n - row) % n;
                const int mirrorCol = (n - col) % n;
                const cv::Vec2d a = spectrum.at<cv::Vec2d>(row, col);
                const cv::Vec2d b = spectrum.at<cv::Vec2d>(mirrorRow, mirrorCol);
                const cv::Vec2d avg((a[0] + b[0]) * 0.5, (a[1] - b[1]) * 0.5);
                spectrum.at<cv::Vec2d>(row, col) = avg;
                spectrum.at<cv::Vec2d>(mirrorRow, mirrorCol) = cv::Vec2d(avg[0], -avg[1]);
            }
        }
        spectrum.at<cv::Vec2d>(0, 0) = cv::Vec2d(0.0, 0.0);

        cv::Mat spatialComplex;
        cv::dft(spectrum, spatialComplex, cv::DFT_INVERSE | cv::DFT_SCALE);
        std::vector<cv::Mat> channels;
        cv::split(spatialComplex, channels);
        sea.z = channels[0].clone();

        cv::Scalar mean;
        cv::Scalar stddev;
        cv::meanStdDev(sea.z, mean, stddev);
        sea.z = sea.z - mean[0];

        return sea;
    }

    MssResult calculateMss(const cv::Mat &z, double dx, double dy)
    {
        MssResult result;
        const int rows = z.rows;
        const int cols = z.cols;
        double sumX = 0.0;
        double sumY = 0.0;
        int count = 0;

        for (int r = 1; r < rows - 1; ++r)
        {
            for (int c = 1; c < cols - 1; ++c)
            {
                const double dzdx = (z.at<double>(r, c + 1) - z.at<double>(r, c - 1)) / (2.0 * dx);
                const double dzdy = (z.at<double>(r + 1, c) - z.at<double>(r - 1, c)) / (2.0 * dy);
                sumX += dzdx * dzdx;
                sumY += dzdy * dzdy;
                ++count;
            }
        }

        result.mssa = sumX / count;
        result.mssc = sumY / count;
        result.mss = result.mssa + result.mssc;
        return result;
    }

    cv::Mat colorizeElevation(const cv::Mat &z, double minC, double maxC)
    {
        cv::Mat idx(z.size(), CV_8U);
        for (int r = 0; r < z.rows; ++r)
        {
            for (int c = 0; c < z.cols; ++c)
            {
                const double t = (z.at<double>(r, c) - minC) / (maxC - minC);
                idx.at<uchar>(r, c) = static_cast<uchar>(std::clamp(std::round(t * 255.0), 0.0, 255.0));
            }
        }
        cv::Mat colored;
        cv::applyColorMap(idx, colored, seaColorMap(256));
        return colored;
    }

    void drawAxes(cv::Mat &canvas, const cv::Point &origin, int width, int height)
    {
        const cv::Scalar axis(45, 45, 45);
        cv::line(canvas, origin, origin + cv::Point(width, 0), axis, 1, cv::LINE_AA);
        cv::line(canvas, origin, origin - cv::Point(0, height), axis, 1, cv::LINE_AA);
        cv::putText(canvas, "X (m)", origin + cv::Point(width - 55, 28), cv::FONT_HERSHEY_SIMPLEX, 0.55, axis, 1, cv::LINE_AA);
        cv::putText(canvas, "Y (m)", origin - cv::Point(40, height - 15), cv::FONT_HERSHEY_SIMPLEX, 0.55, axis, 1, cv::LINE_AA);
    }

    cv::Mat helperMagTimePlot(const std::vector<double> &magVals, int numPulses, double prf, double rngVal)
    {
        const int width = 920;
        const int height = 560;
        const int left = 95;
        const int right = 35;
        const int top = 70;
        const int bottom = 85;
        const cv::Rect plotArea(left, top, width - left - right, height - top - bottom);

        cv::Mat canvas(height, width, CV_8UC3, cv::Scalar(255, 255, 255));
        if (magVals.empty() || numPulses <= 0 || prf <= 0.0)
        {
            cv::putText(canvas, "No magnitude data", cv::Point(310, 280), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                        cv::Scalar(40, 40, 40), 2, cv::LINE_AA);
            return canvas;
        }

        const int n = std::min<int>(static_cast<int>(magVals.size()), numPulses);
        const double xMin = 1.0 / prf;
        const double xMax = static_cast<double>(numPulses) / prf;
        const double yMin = -20.0;
        const double yMax = 0.0;

        auto toPoint = [&](int idx, double yVal)
        {
            const double t = static_cast<double>(idx + 1) / prf;
            const double xNorm = (xMax > xMin) ? (t - xMin) / (xMax - xMin) : 0.0;
            const double yClamped = std::clamp(yVal, yMin, yMax);
            const double yNorm = (yClamped - yMin) / (yMax - yMin);
            const int px = plotArea.x + cvRound(xNorm * plotArea.width);
            const int py = plotArea.y + plotArea.height - cvRound(yNorm * plotArea.height);
            return cv::Point(px, py);
        };

        const cv::Scalar gridColor(225, 225, 225);
        const cv::Scalar axisColor(55, 55, 55);
        for (int i = 0; i <= 5; ++i)
        {
            const int x = plotArea.x + cvRound(i * plotArea.width / 5.0);
            const int y = plotArea.y + cvRound(i * plotArea.height / 5.0);
            cv::line(canvas, cv::Point(x, plotArea.y), cv::Point(x, plotArea.y + plotArea.height), gridColor, 1, cv::LINE_AA);
            cv::line(canvas, cv::Point(plotArea.x, y), cv::Point(plotArea.x + plotArea.width, y), gridColor, 1, cv::LINE_AA);
        }
        cv::rectangle(canvas, plotArea, axisColor, 1, cv::LINE_AA);

        for (int i = 0; i <= 5; ++i)
        {
            const double timeVal = xMin + (xMax - xMin) * i / 5.0;
            const int x = plotArea.x + cvRound(i * plotArea.width / 5.0);
            cv::putText(canvas, cv::format("%.3f", timeVal), cv::Point(x - 24, plotArea.y + plotArea.height + 28),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, axisColor, 1, cv::LINE_AA);

            const double magVal = yMax - (yMax - yMin) * i / 5.0;
            const int y = plotArea.y + cvRound(i * plotArea.height / 5.0);
            cv::putText(canvas, cv::format("%.0f", magVal), cv::Point(45, y + 5),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, axisColor, 1, cv::LINE_AA);
        }

        std::vector<cv::Point> curve;
        curve.reserve(n);
        for (int i = 0; i < n; ++i)
        {
            curve.push_back(toPoint(i, magVals[i]));
        }
        if (curve.size() >= 2)
        {
            cv::polylines(canvas, curve, false, cv::Scalar(230, 105, 25), 2, cv::LINE_AA);
        }

        cv::putText(canvas, cv::format("Magnitude versus Time at Range %.2f (m)", rngVal),
                    cv::Point(210, 38), cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(25, 25, 25), 2, cv::LINE_AA);
        cv::putText(canvas, "Time (sec)", cv::Point(plotArea.x + plotArea.width / 2 - 50, height - 22),
                    cv::FONT_HERSHEY_SIMPLEX, 0.58, axisColor, 1, cv::LINE_AA);
        cv::putText(canvas, "Magnitude (dB)", cv::Point(8, 42),
                    cv::FONT_HERSHEY_SIMPLEX, 0.58, axisColor, 1, cv::LINE_AA);

        return canvas;
    }

    cv::Mat makeHeightMapImage(const SeaSurface &sea)
    {
        cv::Scalar mean;
        cv::Scalar stddev;
        cv::meanStdDev(sea.z, mean, stddev);
        const double minC = -4.0 * stddev[0];
        const double maxC = 4.0 * stddev[0];
        cv::Mat colored = colorizeElevation(sea.z, minC, maxC);
        cv::resize(colored, colored, cv::Size(900, 900), 0.0, 0.0, cv::INTER_CUBIC);

        cv::Mat canvas(colored.rows + 105, colored.cols + 90, CV_8UC3, cv::Scalar(255, 255, 255));
        colored.copyTo(canvas(cv::Rect(70, 35, colored.cols, colored.rows)));
        cv::rectangle(canvas, cv::Rect(70, 35, colored.cols, colored.rows), cv::Scalar(30, 30, 30), 1, cv::LINE_AA);
        cv::putText(canvas, "Sea Surface Elevations", cv::Point(260, 24), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(20, 20, 20), 2, cv::LINE_AA);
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

    cv::Mat makeSurfacePlotImage(const SeaSurface &sea)
    {
        cv::Scalar mean;
        cv::Scalar stddev;
        cv::meanStdDev(sea.z, mean, stddev);
        const double minC = -4.0 * stddev[0];
        const double maxC = 4.0 * stddev[0];
        const cv::Mat colors = colorizeElevation(sea.z, minC, maxC);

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
        for (int r = 0; r < sea.z.rows - step; r += step)
        {
            for (int c = 0; c < sea.z.cols - step; c += step)
            {
                std::array<cv::Point, 4> poly;
                const std::array<std::pair<int, int>, 4> corners = {{{r, c}, {r, c + step}, {r + step, c + step}, {r + step, c}}};
                double depth = 0.0;
                for (int i = 0; i < 4; ++i)
                {
                    const int rr = corners[i].first;
                    const int cc = corners[i].second;
                    const double zView = std::clamp(sea.z.at<double>(rr, cc), zlimMin, zlimMax);
                    const cv::Point2d p = projectPoint(sea.x[cc], sea.y[rr], zView, xyScale, zScale, center);
                    poly[i] = cv::Point(cvRound(p.x), cvRound(p.y));
                    depth += sea.x[cc] + sea.y[rr];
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
        drawAxes(canvas, cv::Point(165, 735), 230, 140);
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

} // namespace

int main(int argc, char **argv)
{
    const bool showGui = !(argc > 1 && std::string(argv[1]) == "--no-gui");
    const double prf = 500000.0;
    const double L = 100.0;
    const int N = 512;
    const double resSurface = L / N;
    const double rdrht = 100.0;
    const cv::Vec3d rdrpos(-L / 2.0, 0.0, rdrht);
    const int numPulses = static_cast<int>(prf);
    const double scenarioUpdateTime = 1.0 / prf;
    const double scenarioUpdateRate = prf;
    const double simTime = scenarioUpdateTime * (numPulses - 1);
    const double U = 5.0;
    const double Udir = 0.0;

    (void)rdrpos;
    (void)scenarioUpdateRate;
    (void)simTime;

    SeaSurface sea = generateSeaSurface(N, L, U, Udir, 2021);

    double minVal = 0.0;
    double maxVal = 0.0;
    cv::minMaxLoc(sea.z, &minVal, &maxVal);
    const double sigHgt = (maxVal - minVal) / 3.0;
    const MssResult mss = calculateMss(sea.z, resSurface, resSurface);

    const cv::Mat surfacePlot = makeSurfacePlotImage(sea);
    const cv::Mat heightMap = makeHeightMapImage(sea);
    cv::imwrite("sea_surface_plot.png", surfacePlot);
    cv::imwrite("sea_surface_heightmap.png", heightMap);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "PRF: " << prf << " Hz\n";
    std::cout << "Grid: " << N << " x " << N << ", resolution: " << resSurface << " m\n";
    std::cout << "Scenario update time: " << scenarioUpdateTime << " s\n";
    std::cout << "Wind speed U: " << U << " m/s, direction: " << Udir << " rad\n";
    std::cout << "Significant wave height estimate: " << sigHgt << " m\n";
    std::cout << "MSS total: " << mss.mss << ", along-x: " << mss.mssa << ", cross-y: " << mss.mssc << "\n";
    std::cout << "Wrote sea_surface_plot.png and sea_surface_heightmap.png\n";
    if (showGui)
    {
        std::cout << "Showing images with cv::imshow. Press any key in an image window to exit.\n";
        cv::imshow("Sea Surface Elevations", surfacePlot);
        cv::imshow("Sea Surface Height Map", heightMap);
        cv::waitKey(0);
    }

    return 0;
}

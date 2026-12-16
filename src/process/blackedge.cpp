#include "blackedge.h"

#include <opencv2/imgproc.hpp>
#include <vector>
#include <algorithm>
#include <cmath>

// 需要看调试掩膜时，把下面的 0 改成 1 重新编译。
// 默认关闭，避免批处理每张图都生成 debug_mask_*.jpg。
#ifndef BSC_BLACKEDGE_DEBUG_WRITE
#define BSC_BLACKEDGE_DEBUG_WRITE 0
#endif

#if BSC_BLACKEDGE_DEBUG_WRITE
#include <opencv2/imgcodecs.hpp>
#include <QDir>
#include <QDateTime>
#include <QDebug>
#endif

namespace process {

// ============================================================
// 估计纸张底色亮度
// ============================================================
double BlackEdge::estimatePaperGray(const cv::Mat &gray, const BlackEdgeOptions &options)
{
    if (gray.empty()) return 255.0;

    cv::Mat g;
    if (gray.channels() == 1) g = gray;
    else if (gray.channels() == 3) cv::cvtColor(gray, g, cv::COLOR_BGR2GRAY);
    else cv::cvtColor(gray, g, cv::COLOR_BGRA2GRAY);

    cv::Mat small;
    const int maxSide = 800;
    const int longest = std::max(g.cols, g.rows);
    if (longest > maxSide) {
        const double scale = static_cast<double>(maxSide) / longest;
        cv::resize(g, small, cv::Size(), scale, scale, cv::INTER_AREA);
    } else {
        small = g;
    }

    int histSize = 256;
    float range[] = { 0, 256 };
    const float* histRange = { range };

    cv::Mat hist;
    cv::calcHist(&small, 1, 0, cv::Mat(), hist, 1, &histSize, &histRange);

    const double total = static_cast<double>(small.rows) * small.cols;
    const double percentile =
        std::max(0.05, std::min(0.99, options.paperPercentile));
    const double target = total * percentile;

    double acc = 0.0;
    for (int i = 0; i < 256; ++i) {
        acc += hist.at<float>(i);
        if (acc >= target) {
            return static_cast<double>(i);
        }
    }
    return 255.0;
}

// ============================================================
// 黑边去除：只涂白，不裁边，保护印章
// ============================================================
BlackEdgeResult BlackEdge::removeBlackEdge(const cv::Mat &src,
                                           const BlackEdgeOptions &options)
{
    BlackEdgeResult result;
    if (src.empty()) return result;

    const int W = src.cols;
    const int H = src.rows;
    if (W < 32 || H < 32) {
        result.image = src.clone();
        result.ok = true;
        result.skipped = true;
        return result;
    }

    cv::Mat gray;
    if (src.channels() == 3) cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    else if (src.channels() == 4) cv::cvtColor(src, gray, cv::COLOR_BGRA2GRAY);
    else gray = src;

    // 纸张底色统计
    result.paperGray = estimatePaperGray(gray, options);

    // ---- 1. 印章保护掩膜 ----
    cv::Mat protectMask = cv::Mat::zeros(gray.size(), CV_8UC1);

    if (src.channels() >= 3) {
        cv::Mat bgr;
        if (src.channels() == 4) cv::cvtColor(src, bgr, cv::COLOR_BGRA2BGR);
        else bgr = src;

        cv::Mat hsv;
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

        // 严格红色：H 0~10 / 170~180，S >= 45，V >= 50
        cv::Mat maskRed1, maskRed2;
        cv::inRange(hsv, cv::Scalar(0, 45, 50), cv::Scalar(10, 255, 255), maskRed1);
        cv::inRange(hsv, cv::Scalar(170, 45, 50), cv::Scalar(180, 255, 255), maskRed2);
        cv::bitwise_or(maskRed1, maskRed2, protectMask);
    }

    // 合并外部传入掩膜（校验尺寸和面积，防止全图误保护）
    if (!options.protectMask.empty() && options.protectMask.size() == gray.size()) {
        cv::Mat ext;
        if (options.protectMask.channels() == 1) {
            ext = options.protectMask;
        } else {
            cv::Mat tmp;
            if (options.protectMask.channels() == 4) {
                cv::cvtColor(options.protectMask, tmp, cv::COLOR_BGRA2GRAY);
            } else {
                cv::cvtColor(options.protectMask, tmp, cv::COLOR_BGR2GRAY);
            }
            cv::threshold(tmp, ext, 0, 255, cv::THRESH_BINARY);
        }

        if (!ext.empty()) {
            const double extRatio =
                static_cast<double>(cv::countNonZero(ext)) /
                (static_cast<double>(W) * H);

            // 超过整图 35% 的掩膜通常是误判全图，不直接采用
            if (extRatio > 0.0 && extRatio <= 0.35) {
                cv::bitwise_or(protectMask, ext, protectMask);
            }
        }
    }

    // 印章保护圈膨胀，按分辨率自适应，约 12px
    const int protectDilate = std::max(7, std::min(19, (W + H) / 500));
    if (cv::countNonZero(protectMask) > 0) {
        int ksz = protectDilate;
        if (ksz % 2 == 0) ++ksz;
        cv::dilate(protectMask, protectMask,
                   cv::getStructuringElement(cv::MORPH_RECT, cv::Size(ksz, ksz)));
    }

    // ---- 2. 自适应阈值抓相对暗区 ----
    cv::Mat adaptiveDark;
    cv::adaptiveThreshold(gray, adaptiveDark, 255,
                          cv::ADAPTIVE_THRESH_GAUSSIAN_C,
                          cv::THRESH_BINARY_INV,
                          21, 15.0);

    // ---- 3. 补充绝对暗阈值，抓粗黑边中心 ----
    const double darkRatio =
        std::max(0.35, std::min(0.65, options.darkRatio));
    const double absThresh =
        std::min(140.0, result.paperGray * darkRatio);
    result.darkThreshold = absThresh;

    cv::Mat absDark;
    cv::threshold(gray, absDark, absThresh, 255, cv::THRESH_BINARY_INV);

    cv::Mat binary;
    cv::bitwise_or(adaptiveDark, absDark, binary);

    // ---- 4. 轻量开运算，去掉细文字/噪点，不吃窄黑边 ----
    int openK = options.smoothKernelSize;
    if (openK < 3) openK = 3;
    if (openK % 2 == 0) ++openK;
    openK = std::min(openK, 9);

    cv::Mat opened;
    cv::morphologyEx(binary, opened, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT,
                                               cv::Size(openK, openK)));

    // ---- 5. 轻量闭运算，连接小断点 ----
    int gap = options.gapTolerance;
    if (gap < 1) gap = 1;
    if (gap > 15) gap = 15;
    int closeK = gap * 2 + 1;
    if (closeK < 3) closeK = 3;

    cv::Mat closed;
    cv::morphologyEx(opened, closed, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT,
                                               cv::Size(closeK, closeK)));

    // ---- 6. 边缘带：黑边只可能出现在四周 maxScanRatio 内 ----
    double ratio = options.maxScanRatio;
    if (ratio < 0.05) ratio = 0.05;
    if (ratio > 0.45) ratio = 0.45;

    const int bandX = std::max(20, static_cast<int>(std::ceil(W * ratio)));
    const int bandY = std::max(20, static_cast<int>(std::ceil(H * ratio)));

    cv::Mat edgeBand = cv::Mat::zeros(gray.size(), CV_8UC1);
    edgeBand.rowRange(0, std::min(H, bandY)).setTo(255);
    edgeBand.rowRange(std::max(0, H - bandY), H).setTo(255);
    edgeBand.colRange(0, std::min(W, bandX)).setTo(255);
    edgeBand.colRange(std::max(0, W - bandX), W).setTo(255);

    // ---- 7. 连通域：只保留贴边、且大部分在边缘带的大块 ----
    cv::Mat labels, stats, centroids;
    const int nLabels = cv::connectedComponentsWithStats(
        closed, labels, stats, centroids, 8, CV_32S);

    cv::Mat blackMask = cv::Mat::zeros(gray.size(), CV_8UC1);

    const int edgeTouch = std::max(5, std::min(W, H) / 200);
    const int minArea = std::max(60, (W + H) / 120);

    for (int i = 1; i < nLabels; ++i) {
        const int x = stats.at<int>(i, cv::CC_STAT_LEFT);
        const int y = stats.at<int>(i, cv::CC_STAT_TOP);
        const int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
        const int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        const int area = stats.at<int>(i, cv::CC_STAT_AREA);

        if (area < minArea) continue;

        const bool touchesEdge =
            (x <= edgeTouch) ||
            (y <= edgeTouch) ||
            (x + w >= W - edgeTouch) ||
            (y + h >= H - edgeTouch);

        if (!touchesEdge) continue;

        // 贴边长度过滤，避免紧贴边缘的大字误判
        const int touchTop = (y <= edgeTouch) ? w : 0;
        const int touchBottom = (y + h >= H - edgeTouch) ? w : 0;
        const int touchLeft = (x <= edgeTouch) ? h : 0;
        const int touchRight = (x + w >= W - edgeTouch) ? h : 0;

        const int maxTouchLen =
            std::max(std::max(touchTop, touchBottom),
                     std::max(touchLeft, touchRight));

        if (maxTouchLen < std::max(20, edgeTouch * 2)) continue;

        const cv::Rect rect(x, y, w, h);

        // 在该连通域 ROI 内判断像素是否主要位于边缘带
        cv::Mat lblRoi = labels(rect);
        cv::Mat bandRoi = edgeBand(rect);

        cv::Mat eq;
        cv::compare(lblRoi, cv::Scalar(i), eq, cv::CMP_EQ);

        cv::Mat inBand;
        cv::bitwise_and(eq, bandRoi, inBand);

        const int inBandCount = cv::countNonZero(inBand);
        if (inBandCount <= 0) continue;

        const double inBandRatio =
            static_cast<double>(inBandCount) / static_cast<double>(area);
        if (inBandRatio < 0.85) continue;

        // 只保留连通域真实像素，不填充外轮廓内部，
        // 避免四边黑框环把整页涂白
        cv::Mat outRoi = blackMask(rect);
        outRoi.setTo(255, eq);
    }

    // ---- 8. 轻度膨胀，吃掉边缘过渡带 ----
    int expand = options.expandPixels;
    if (expand < 0) expand = 0;
    if (expand > 15) expand = 15;

    if (expand > 0 && cv::countNonZero(blackMask) > 0) {
        const int eK = expand * 2 + 1;
        cv::Mat expanded;
        cv::dilate(blackMask, expanded,
                   cv::getStructuringElement(cv::MORPH_RECT,
                                             cv::Size(eK, eK)));

        // 膨胀也限制在边缘带内
        cv::bitwise_and(expanded, edgeBand, blackMask);
    }

    // ---- 9. 扣除印章保护掩膜 ----
    cv::Mat finalMask;
    cv::bitwise_and(blackMask, ~protectMask, finalMask);

    // ---- 10. 可选调试图（默认关闭） ----
#if BSC_BLACKEDGE_DEBUG_WRITE
    try {
        cv::Mat debugImg = src.clone();
        if (debugImg.channels() == 1) {
            cv::cvtColor(debugImg, debugImg, cv::COLOR_GRAY2BGR);
        } else if (debugImg.channels() == 4) {
            cv::cvtColor(debugImg, debugImg, cv::COLOR_BGRA2BGR);
        }

        if (debugImg.channels() == 3) {
            debugImg.setTo(cv::Scalar(0, 0, 255), finalMask);
            debugImg.setTo(cv::Scalar(0, 255, 0), protectMask);
        }

        const QString debugPath =
            QDir::currentPath() + "/debug_mask_" +
            QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss_zzz") +
            ".jpg";

        cv::imwrite(debugPath.toLocal8Bit().toStdString(), debugImg);
        qDebug() << "【黑边调试】已生成调试图:" << debugPath;
    } catch (...) {
    }
#endif

    // ---- 11. 执行涂白，不裁边 ----
    cv::Mat dst = src.clone();

    if (options.fillWhite) {
        cv::Scalar white;
        if (src.channels() == 4) white = cv::Scalar(255, 255, 255, 255);
        else if (src.channels() == 3) white = cv::Scalar(255, 255, 255);
        else white = cv::Scalar(255);

        dst.setTo(white, finalMask);
    }

    // ---- 12. 统计结果 ----
    result.image = dst;
    result.filledPixels = cv::countNonZero(finalMask);
    result.skipped = (result.filledPixels == 0);
    result.ok = true;

    if (result.filledPixels > 0) {
        cv::Mat topBand =
            finalMask(cv::Rect(0, 0, W, std::min(H, bandY)));
        cv::Mat bottomBand =
            finalMask(cv::Rect(0, std::max(0, H - bandY),
                               W, std::min(H, bandY)));
        cv::Mat leftBand =
            finalMask(cv::Rect(0, 0, std::min(W, bandX), H));
        cv::Mat rightBand =
            finalMask(cv::Rect(std::max(0, W - bandX), 0,
                               std::min(W, bandX), H));

        result.topPixels = static_cast<int>(
            std::lround(static_cast<double>(cv::countNonZero(topBand)) / W));
        result.bottomPixels = static_cast<int>(
            std::lround(static_cast<double>(cv::countNonZero(bottomBand)) / W));
        result.leftPixels = static_cast<int>(
            std::lround(static_cast<double>(cv::countNonZero(leftBand)) / H));
        result.rightPixels = static_cast<int>(
            std::lround(static_cast<double>(cv::countNonZero(rightBand)) / H));
    }

    return result;
}

} // namespace process
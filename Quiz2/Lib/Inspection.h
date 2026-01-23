#pragma once
#include <iostream>
#include <opencv2/opencv.hpp>
#include <vector>
#include "xvtCV/xvtInspection.h"
#include "Lib.h"

#include "xvtCV/Utils.h"
#include "xvtCV/Peak.h"


namespace xvt
{
	class DetectionResult : public InspectionResult
	{
	public:
		void DrawResult(cv::Mat& img, cv::Point offSetPoint = cv::Point(), CVPen pen = CVPen());

	public:
		cv::Rect mRoi;
		VecPoint mOuterLinePoints;
		VecPoint mInnerLinePoints;
		VecPoint mArrowPoints;
		VecFloat mMinMaxRangeVec;
		VecPoint mInnerJellyRollPoints;
		int mMinDistance;
		int mMaxDistance;
		int mAvgDistance;
		float mMinDistance_mm;
		float mMaxDistance_mm;
		float mAvgDistance_mm;
	};

	class Detection {
	public:
		auto Inspect(cv::Mat const& img, int idx) -> DetectionResult;
		auto InspectOuterLine(cv::Mat const& img) -> int;
		auto InspectInnerLine(cv::Mat const& img, int outerLinePosition) -> int;
		auto InspectInnerJellyRoll(cv::Mat const& img, cv::Point offset) -> VecPoint;
	public:
		cv::Rect mRoi1 = cv::Rect(1460, 760, 410, 1140);
		cv::Rect mRoi2 = cv::Rect(500, 700, 700, 1050);
		cv::Rect mRoi3 = cv::Rect(2150, 850, 300, 800);
		cv::Rect mRoi4 = cv::Rect(500, 900, 350, 800);
		cv::Rect mRoi5 = cv::Rect(1300, 750, 700, 300);
		cv::Rect mRoi6 = cv::Rect(1350, 1100, 650, 400);
		cv::Rect mRoi7 = cv::Rect(1200, 750, 600, 300);
		cv::Rect mRoi8 = cv::Rect(1200, 1300, 800, 300);

		int mOuterLineProminence = 50;
		int mOuterLineDistance = 5;
		int mInnerLineProminence = 50;
		int mInnerLineDistance = 5;

		float mPixelSize = 0.00975; //mm/pixel

		//Valid range for jelly roll distance
		float mMinJellyRollDistance1	= 3.5;
		int mMaxJellyRollDistance1		= 4.5;

		float mMinJellyRollDistance2	= 3.950;
		float mMaxJellyRollDistance2	= 4.050;

		float mMinJellyRollDistance3	= 1.495;
		float mMaxJellyRollDistance3	= 1.505;

		float mMinJellyRollDistance4	= 1.0;
		float mMaxJellyRollDistance4	= 2.0;

		float mMinJellyRollDistance5	= 1.45;
		float mMaxJellyRollDistance5	= 1.55;

		float mMinJellyRollDistance6	= 1.495;
		float mMaxJellyRollDistance6	= 1.505;

		float mMinJellyRollDistance7	= 1.0;
		float mMaxJellyRollDistance7	= 2.0;

		float mMinJellyRollDistance8	= 1.450;
		float mMaxJellyRollDistance8	= 1.550;
	};
}


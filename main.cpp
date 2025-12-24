#include <iostream>
#include <opencv2/opencv.hpp>
#include <dlib/opencv.h>
#include <dlib/image_processing.h>
#include <dlib/image_io.h>
#include <dlib/gui_widgets.h>
#include <dlib/image_processing/frontal_face_detector.h>
#include <cmath>
#include <deque>
#include <chrono>

double euclidian(cv::Point2f& p1, cv::Point2f& p2){
    return cv::norm(p1 - p2);
}

double computeEAR(std::vector<cv::Point2f>& eye){
    double A = euclidian(eye[1], eye[5]);
    double B = euclidian(eye[2], eye[4]);
    double C = euclidian(eye[0], eye[3]);
    return (A+B) / (2.0 * C);
}

std::vector<cv::Point2f> extractEyeLandmarks(dlib::full_object_detection& shape, bool left){
    std::vector<cv::Point2f> eye;
    int start = left ? 36 : 42;
    for (int i = 0; i<6; ++i){
        auto pt = shape.part(start + i);
        eye.emplace_back(pt.x(), pt.y());
    }
    return eye;
}

double getCurrentTimeInSeconds(){
    auto now = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(now.time_since_epoch()).count();
}

bool blink_calibration(bool& calibrated, std::deque<double>& blink_timestamps, double& baseline_blink_rate){
    const double calibration_duration = 30.0;
    static double calibration_start_time = getCurrentTimeInSeconds();

    double now = getCurrentTimeInSeconds();
    if(!calibrated && (now - calibration_start_time >= calibration_duration)){
        baseline_blink_rate = static_cast<double>(blink_timestamps.size());
        calibrated = true;
    }
    return calibrated;
}

int main() {
    cv::VideoCapture cap(0);
    if (!cap.isOpened()){
        std::cerr << "Error opening cam" << std::endl;
        return -1;
    }

    dlib::frontal_face_detector detector = dlib::get_frontal_face_detector();
    dlib::shape_predictor pose_model;
    dlib::deserialize("shape_predictor_68_face_landmarks.dat") >> pose_model;

    int closed_eye_frames = 0;
    const int closed_eye_threshold = 15;
    const double EAR_threshold = 0.21;

    double scale_factor = 0.5;

    std::vector<dlib::rectangle> faces;
    dlib::full_object_detection last_shape;

    std::deque<bool> eye_state_window;
    const int window_size = 300; // 10s @ 30fps

    int blink_count = 0;
    std::deque<double> blink_timestamps;
    double baseline_blink_rate = 0.0;

    bool calibrated = false;

    bool was_closed = false;

    while (true){
        calibrated = blink_calibration(calibrated, blink_timestamps, baseline_blink_rate);
        cv::Mat frame, gray, small_gray;
        cap >> frame;
        if(frame.empty()) break;

        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        bool eyes_open = false;

        cv::resize(gray, small_gray, cv::Size(), scale_factor, scale_factor);
        dlib::cv_image<unsigned char> cimg_small(small_gray);

        faces = detector(cimg_small);

        for (auto& face_small : faces){
            dlib::rectangle face_scaled(
                    long(std::round(face_small.left() / scale_factor)),
                    long(std::round(face_small.top() / scale_factor)),
                    long(std::round(face_small.right() / scale_factor)),
                    long(std::round(face_small.bottom() / scale_factor))
                    );

            dlib::cv_image<unsigned char> cimg(gray);
            dlib::full_object_detection shape = pose_model(cimg, face_scaled);
            last_shape = shape;

            auto left_eye = extractEyeLandmarks(shape, true);
            auto right_eye = extractEyeLandmarks(shape, false);

            double leftEAR = computeEAR(left_eye);
            double rightEAR = computeEAR(right_eye);
            double avgEAR = (leftEAR + rightEAR) / 2.0;

            for (auto& pt: left_eye) cv::circle(frame, pt, 2, {0,255,0}, -1);
            for (auto& pt: right_eye) cv::circle(frame, pt, 2, {0,255,0}, -1);

            if (avgEAR > EAR_threshold){
                eyes_open = true;
            }

            bool eyes_closed_now = (avgEAR < EAR_threshold);
            eye_state_window.push_back(eyes_closed_now);
            if(eye_state_window.size() > window_size){
                eye_state_window.pop_front();
            }

            int closed_count = std::count(eye_state_window.begin(), eye_state_window.end(), true);
            double percloss = 100.0 * closed_count / eye_state_window.size();

            if (eyes_closed_now && !was_closed){
                was_closed = true;
            }
            else if(!eyes_closed_now && was_closed){
                blink_count++;
                was_closed = false;
                double now = getCurrentTimeInSeconds();
                blink_timestamps.push_back(now);

                while (!blink_timestamps.empty() && now - blink_timestamps.front() > 60.0){
                    blink_timestamps.pop_front();
                }
            }

            if(calibrated){
                double blink_rate = static_cast<double>(blink_timestamps.size());

                std::string blink_rate_text = "Blink Rate: " + std::to_string(blink_rate) + " bpm";
                cv::putText(frame, blink_rate_text, {10, 90}, cv::FONT_HERSHEY_SIMPLEX, 0.7, {0,255,255},2);

                if (baseline_blink_rate > 0 && blink_rate > baseline_blink_rate * 1.3){
                    cv::putText(frame, "High Blink Rate!", {50, 120}, cv::FONT_HERSHEY_SIMPLEX, 1.0, {0,0,255},2);
                }
            }

            std::string ear_text = "EAR: " + std::to_string(avgEAR).substr(0,5);
            std::string percloss_text = "PERCLOS: " + std::to_string(percloss).substr(0,5) + "%";

            cv::putText(frame, ear_text, {10, 30}, cv::FONT_HERSHEY_SIMPLEX, 0.7, {255, 255, 255}, 2);
            cv::putText(frame, percloss_text, {10,60}, cv::FONT_HERSHEY_SIMPLEX, 0.7, {255,255,0},2);
        }

        if(!eyes_open){
            closed_eye_frames++;
        }
        else{
            closed_eye_frames = 0;
        }
        if (closed_eye_frames > closed_eye_threshold){
            cv::putText(frame, "EEPY", {50,60}, cv::FONT_HERSHEY_SIMPLEX, 1.0, {0,0,255}, 2);
        }

        cv::imshow("Driver Drowsiness Detection", frame);
        if (cv::waitKey(10) == 27) break;
    }
    return 0;
}

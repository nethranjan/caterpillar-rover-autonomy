#include <atomic>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>

#include <ignition/msgs/model.pb.h>
#include <ignition/msgs/odometry.pb.h>
#include <ignition/msgs/twist.pb.h>
#include <ignition/transport/Node.hh>

namespace
{
struct WheelState
{
  double vel{0.0};
  double effort{0.0};
};

struct TelemetryState
{
  std::mutex mtx;
  double gtVx{0.0};
  double gtVy{0.0};
  double gtWz{0.0};
  double posX{0.0};
  double posY{0.0};
  double posZ{0.0};
  double encVx{0.0};
  double encWz{0.0};
  std::unordered_map<std::string, WheelState> wheels;
};
}  // namespace

int main()
{
  ignition::transport::Node node;
  auto pub = node.Advertise<ignition::msgs::Twist>("/cmd_vel");

  TelemetryState state;

  std::function<void(const ignition::msgs::Odometry &)> gtCb =
      [&](const ignition::msgs::Odometry & _msg)
  {
    std::lock_guard<std::mutex> lock(state.mtx);
    state.gtVx = _msg.twist().linear().x();
    state.gtVy = _msg.twist().linear().y();
    state.gtWz = _msg.twist().angular().z();
    state.posX = _msg.pose().position().x();
    state.posY = _msg.pose().position().y();
    state.posZ = _msg.pose().position().z();
  };

  std::function<void(const ignition::msgs::Odometry &)> encCb =
      [&](const ignition::msgs::Odometry & _msg)
  {
    std::lock_guard<std::mutex> lock(state.mtx);
    state.encVx = _msg.twist().linear().x();
    state.encWz = _msg.twist().angular().z();
  };

  std::function<void(const ignition::msgs::Model &)> jsCb =
      [&](const ignition::msgs::Model & _msg)
  {
    std::lock_guard<std::mutex> lock(state.mtx);
    for (int i = 0; i < _msg.joint_size(); ++i)
    {
      const auto & j = _msg.joint(i);
      if (j.has_axis1())
      {
        state.wheels[j.name()] = {j.axis1().velocity(), j.axis1().force()};
      }
    }
  };

  node.Subscribe("/ground_truth/odom", gtCb);
  node.Subscribe("/odom", encCb);
  node.Subscribe("/joint_states", jsCb);

  std::atomic<bool> running{true};
  std::atomic<double> cmdVx{0.0};
  std::atomic<double> cmdWz{0.0};

  std::thread stdinThread([&]()
  {
    std::string line;
    while (std::getline(std::cin, line))
    {
      std::istringstream iss(line);
      double vx = 0.0, wz = 0.0;
      if (iss >> vx >> wz)
      {
        cmdVx.store(vx);
        cmdWz.store(wz);
        ignition::msgs::Twist msg;
        msg.mutable_linear()->set_x(vx);
        msg.mutable_angular()->set_z(wz);
        pub.Publish(msg);
      }
      else if (line == "QUIT")
      {
        break;
      }
    }
    running.store(false);
  });

  while (running.load())
  {
    // Re-publish active cmd_vel continuously at 20 Hz for smooth arrow-key hold
    ignition::msgs::Twist tmsg;
    tmsg.mutable_linear()->set_x(cmdVx.load());
    tmsg.mutable_angular()->set_z(cmdWz.load());
    pub.Publish(tmsg);

    {
      std::lock_guard<std::mutex> lock(state.mtx);
      const auto fl = state.wheels["front_left_wheel_joint"];
      const auto fr = state.wheels["front_right_wheel_joint"];
      const auto rl = state.wheels["rear_left_wheel_joint"];
      const auto rr = state.wheels["rear_right_wheel_joint"];

      std::cout << std::fixed << std::setprecision(4)
                << "{\"gt_vx\":" << state.gtVx
                << ",\"gt_vy\":" << state.gtVy
                << ",\"gt_wz\":" << state.gtWz
                << ",\"x\":" << state.posX
                << ",\"y\":" << state.posY
                << ",\"z\":" << state.posZ
                << ",\"enc_vx\":" << state.encVx
                << ",\"enc_wz\":" << state.encWz
                << ",\"fl_w\":" << fl.vel << ",\"fl_t\":" << fl.effort
                << ",\"fr_w\":" << fr.vel << ",\"fr_t\":" << fr.effort
                << ",\"rl_w\":" << rl.vel << ",\"rl_t\":" << rl.effort
                << ",\"rr_w\":" << rr.vel << ",\"rr_t\":" << rr.effort
                << "}\n" << std::flush;
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }

  if (stdinThread.joinable())
  {
    stdinThread.join();
  }
  return 0;
}

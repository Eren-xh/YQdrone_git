"""Temporary MAVLink ground station for the pre-impact SITL demonstration."""

from pymavlink.dialects.v20 import ardupilotmega as mav


GUIDED = 4
POSITION_ONLY = (
    mav.POSITION_TARGET_TYPEMASK_VX_IGNORE | mav.POSITION_TARGET_TYPEMASK_VY_IGNORE |
    mav.POSITION_TARGET_TYPEMASK_VZ_IGNORE | mav.POSITION_TARGET_TYPEMASK_AX_IGNORE |
    mav.POSITION_TARGET_TYPEMASK_AY_IGNORE | mav.POSITION_TARGET_TYPEMASK_AZ_IGNORE |
    mav.POSITION_TARGET_TYPEMASK_YAW_IGNORE | mav.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE
)


class ApproachStation:
    def __init__(self, target_ned, height):
        self.mavlink = mav.MAVLink(self, srcSystem=255, srcComponent=mav.MAV_COMP_ID_MISSIONPLANNER)
        self.mavlink.robust_parsing = True
        self.buffer = bytearray()
        self.target_ned = target_ned
        self.height = height
        self.vehicle = None
        self.mode = None
        self.armed = False
        self.relative_alt = None
        self.takeoff_accepted = False
        self.sent_position = False
        self.position_stream_requested = False
        self.next_command = 0.0
        self.next_heartbeat = 0.0
        self.last_ack = None
        self.last_status = ""

    def write(self, data):
        self.buffer.extend(data)

    def observe(self, packets):
        for data in packets:
            for message in self.mavlink.parse_buffer(bytes.fromhex(data)) or ():
                kind = message.get_type()
                sender = (message.get_srcSystem(), message.get_srcComponent())
                if kind == "HEARTBEAT" and message.autopilot == mav.MAV_AUTOPILOT_ARDUPILOTMEGA:
                    self.vehicle = sender
                    self.mode = message.custom_mode
                    self.armed = bool(message.base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED)
                if sender != self.vehicle:
                    continue
                if kind == "GLOBAL_POSITION_INT":
                    self.relative_alt = message.relative_alt / 1000.0
                elif kind == "STATUSTEXT":
                    if not message.text.startswith("PreArm:") and message.text != self.last_status:
                        print(f"SITL: {message.text}", flush=True)
                    self.last_status = message.text
                elif kind == "COMMAND_ACK":
                    ack = (message.command, message.result)
                    if ack != self.last_ack:
                        print(f"MAVLink ACK: command={message.command} result={message.result}", flush=True)
                    self.last_ack = ack
                    if ack == (mav.MAV_CMD_NAV_TAKEOFF, mav.MAV_RESULT_ACCEPTED):
                        self.takeoff_accepted = True

    def commands(self, timestamp):
        if timestamp >= self.next_heartbeat:
            self.mavlink.heartbeat_send(
                mav.MAV_TYPE_GCS, mav.MAV_AUTOPILOT_INVALID, 0, 0, mav.MAV_STATE_ACTIVE
            )
            self.next_heartbeat = timestamp + 1.0

        if self.vehicle is not None and timestamp >= self.next_command:
            system, component = self.vehicle
            self.next_command = timestamp + 1.0
            if not self.position_stream_requested:
                self.mavlink.command_long_send(
                    system, component, mav.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                    mav.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 200_000, 0, 0, 0, 0, 0,
                )
                self.position_stream_requested = True
            if self.mode != GUIDED:
                self.mavlink.set_mode_send(system, mav.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, GUIDED)
            elif not self.armed:
                self.mavlink.command_long_send(
                    system, component, mav.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0
                )
            elif not self.takeoff_accepted:
                self.mavlink.command_long_send(
                    system, component, mav.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, self.height
                )
            elif self.relative_alt is not None and self.relative_alt >= self.height - 0.05:
                self.mavlink.set_position_target_local_ned_send(
                    int(timestamp * 1000) % 2**32, system, component,
                    mav.MAV_FRAME_LOCAL_NED, POSITION_ONLY, *self.target_ned,
                    0, 0, 0, 0, 0, 0, 0, 0,
                )
                if not self.sent_position:
                    print(f"GUIDED local NED target: {self.target_ned}", flush=True)
                    self.sent_position = True
        packet = bytes(self.buffer)
        self.buffer.clear()
        return packet

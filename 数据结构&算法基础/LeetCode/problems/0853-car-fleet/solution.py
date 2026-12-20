class Solution:
    def carFleet(self, target, position, speed):
        fleet = 0
        distance, rate = 0, 1
        for pos, v in sorted(zip(position, speed), reverse=True):
            gap = target - pos
            if gap * rate > distance * v:
                fleet += 1
                distance, rate = gap, v
        return fleet

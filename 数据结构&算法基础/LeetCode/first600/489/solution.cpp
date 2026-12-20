class Solution {
public:
    void cleanRoom(Robot& robot) {
        struct Frame {
            int r, c, dir, done;
        };
        int d[] = {-1, 0, 1, 0, -1};
        auto key = [](int r, int c) { return (uint64_t(uint32_t(r)) << 32) | uint32_t(c); };
        unordered_set<uint64_t> seen{key(0, 0)};
        vector<Frame> st{{0, 0, 0, 0}};
        robot.clean();
        while (!st.empty()) {
            auto& p = st.back();
            if (p.done == 4) {
                st.pop_back();
                if (!st.empty()) {
                    robot.turnRight();
                    robot.turnRight();
                    robot.move();
                    robot.turnRight();
                    robot.turnRight();
                    robot.turnRight();
                }
                continue;
            }
            int dir = (p.dir + p.done++) % 4, r = p.r + d[dir], c = p.c + d[dir + 1];
            if (!seen.count(key(r, c)) && robot.move()) {
                seen.insert(key(r, c));
                robot.clean();
                st.push_back({r, c, dir, 0});
            } else
                robot.turnRight();
        }
    }
};

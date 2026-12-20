class Solution {
    public void cleanRoom(Robot robot) {
        int[] d = {-1, 0, 1, 0, -1};
        Set<Long> seen = new HashSet<>();
        seen.add(0L);
        Deque<int[]> st = new ArrayDeque<>();
        st.push(new int[4]);
        robot.clean();
        while (!st.isEmpty()) {
            int[] p = st.peek();
            if (p[3] == 4) {
                st.pop();
                if (!st.isEmpty()) {
                    robot.turnRight();
                    robot.turnRight();
                    robot.move();
                    robot.turnRight();
                    robot.turnRight();
                    robot.turnRight();
                }
                continue;
            }
            int dir = (p[2] + p[3]++) % 4, r = p[0] + d[dir], c = p[1] + d[dir + 1];
            long key = ((long) r << 32) | (c & 0xffffffffL);
            if (!seen.contains(key) && robot.move()) {
                seen.add(key);
                robot.clean();
                st.push(new int[] {r, c, dir, 0});
            } else
                robot.turnRight();
        }
    }
}

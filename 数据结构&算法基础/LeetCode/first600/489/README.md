# 489. 扫地机器人

困难 · 算法 · [原题](https://leetcode.cn/problems/robot-room-cleaner/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../488/README.md) · [下一题](../490/README.md)

只通过前进、转向和清扫接口覆盖未知房间的所有可达空格。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0489.Robot%20Room%20Cleaner/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 显式栈模拟机器人回溯

把起点记为相对坐标原点。每层保存进入朝向和已试方向数，试完四向时先反向走回父格，恢复原朝向，再右转试下一个方向。

### 为什么成立

一层在检查四个方向后重新面向进入方向，因此返回父格的动作始终有效。每个可达格子在首次进入时清扫，所有相邻通路都会被考察。

时间复杂度为 `O(A)，A 为可达空格数`，辅助空间为 `O(A)`。

### 边界条件

移动失败时不更新坐标。退栈时最后一次右转属于父层，根层结束时无需后退。

### Python 3

```python
class Solution:
    def cleanRoom(self, robot):
        directions = ((-1, 0), (0, 1), (1, 0), (0, -1))
        visited = {(0, 0)}
        stack = [[0, 0, 0, 0]]
        robot.clean()
        while stack:
            r, c, entry, done = stack[-1]
            if done == 4:
                stack.pop()
                if stack:
                    robot.turnRight()
                    robot.turnRight()
                    robot.move()
                    robot.turnRight()
                    robot.turnRight()
                    robot.turnRight()
                continue
            heading = (entry + done) % 4
            dr, dc = directions[heading]
            p = (r + dr, c + dc)
            stack[-1][3] += 1
            if p not in visited and robot.move():
                visited.add(p)
                robot.clean()
                stack.append([*p, heading, 0])
            else:
                robot.turnRight()
```

## C++ 与 Java 的实现细节

以起点为原点，为每个已到达格子建立相对坐标。显式栈保留进入方向和下一次尝试的方向，回退时执行转身、前进、再转身，恢复父节点位置与朝向。对 V 个连通空格，移动和旋转次数 O(V)，额外空间 O(V)。

### C++

```cpp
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
```

### Java

```java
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
```

## 本地复核

Python 3 通过 3 项断言、C++ 通过 0 + 4 组、Java 通过 0 + 4 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)

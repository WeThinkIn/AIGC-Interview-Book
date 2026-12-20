# 45. 跳跃游戏 II

Hot 100 · 第 79 题 · 贪心算法

中等 · 算法 · [原题](https://leetcode.cn/problems/jump-game-ii/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../55/README.md) · [下一题](../763/README.md)

从数组首位出发，求到达终点所需的最少跳跃次数。

**数据范围与要求**　数组长度为 1 到 10,000，每项给出 0 到 1,000 的最大跳跃距离。题目保证末尾可达，要求最少跳跃次数。

Python 3 本次推荐[基础解](main.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[对照解](Alternative.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/jump-game-ii/submissions/764030273/) | 111/111 | 3 ms | 92.07% | 19.9 MB | 46.49% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/jump-game-ii/submissions/764231579/) | 111/111 | 3 ms | 92.05% | 20.1 MB | 5.68% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/jump-game-ii/submissions/764169015/) | 111/111 | 0 ms | 100.00% | 20 MB | 99.95% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/jump-game-ii/submissions/764231629/) | 111/111 | 0 ms | 100.00% | 20.4 MB | 17.58% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/jump-game-ii/submissions/764169064/) | 111/111 | 1 ms | 99.80% | 46.8 MB | 5.62% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/jump-game-ii/submissions/764231674/) | 111/111 | 1 ms | 99.81% | 46.3 MB | 85.60% |

</div>

## 把每次跳跃可达的位置压缩成一层

border 表示当前跳数能够到达的最远位置，reach 表示再跳一步能够覆盖的最远位置。扫描到 border 就完成这一层，跳数加一并扩到 reach。

### 手推一例

输入为 `nums = [2,3,1,1,4]`。

输出 `2`。

第一跳能到下标 1 或 2。下标 1 能继续到 4，下标 2 最多到 3。扫描完整个第一层后可知，第二跳就能到达终点。

### 为什么成立

在当前边界之前，所有可作为下一跳起点的位置都已被考察。它们的最远落点决定了下一层的完整覆盖范围。第一次覆盖终点的层数就是最少跳数。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

只需扫描到倒数第二个位置，不能在终点额外增加一次跳跃。若输入不保证可达，还要检查边界是否停滞。

### 如何选解法

当前步数能覆盖的最后一格就是这一层的边界。扫描完这一层，再用其中能到达的最远位置作为下一层的终点。这样既不需要真的把位置放进队列，也不会提前计算多余的一跳。若取消终点可达的保证，应检测边界是否停止前进。

### Python 3 · 基础解

```python
class Solution:
    def jump(self, nums):
        jumps = border = reach = 0
        for i in range(len(nums) - 1):
            reach = max(reach, i + nums[i])
            if i == border:
                jumps += 1
                border = reach
                if border >= len(nums) - 1:
                    break
        return jumps
```

## Python 3 · 将跳跃次数看成逐层扩张的距离

区间内保存这一跳首次到达的下标，扫描它们能够扩张到的最远位置，再整体换到下一层。任一位置直接覆盖终点时立即返回当前层数加一，因为层次顺序保证没有更短的路径。题目保证终点可达。每个下标只访问一次，时间 O(n)，辅助空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def jump(self, nums):
        last = len(nums) - 1
        left = right = steps = 0
        while right < last:
            far = right
            for i in range(left, right + 1):
                p = i + nums[i]
                if p >= last:
                    return steps + 1
                if p > far:
                    far = p
            left, right = right + 1, far
            steps += 1
        return steps
```

## C++ 与 Java 的实现细节

把同样步数能到达的位置视为一层。在层内更新能触及的最远点，走到边界才增加一次跳跃。时间 O(n)，额外空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    int jump(vector<int>& nums) {
        int end = 0, reach = 0, steps = 0, n = nums.size();
        for (int i = 0; i < n - 1; i++) {
            reach = max(reach, i + nums[i]);
            if (i == end) {
                steps++;
                end = reach;
                if (end >= n - 1) break;
            }
        }
        return steps;
    }
};
```

## C++ · 将跳跃次数看成逐层扩张的距离

区间内保存这一跳首次到达的下标，扫描它们能够扩张到的最远位置，再整体换到下一层。任一位置直接覆盖终点时立即返回当前层数加一，因为层次顺序保证没有更短的路径。题目保证终点可达。每个下标只访问一次，时间 O(n)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    int jump(vector<int>& nums) {
        int last = nums.size() - 1, l = 0, r = 0, steps = 0;
        while (r < last) {
            int next = r;
            ++steps;
            for (int i = l; i <= r; ++i) {
                if (i + nums[i] >= last) return steps;
                next = max(next, i + nums[i]);
            }
            l = r + 1;
            r = next;
        }
        return steps;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int jump(int[] nums) {
        int end = 0, reach = 0, steps = 0, n = nums.length;
        for (int i = 0; i < n - 1; i++) {
            reach = Math.max(reach, i + nums[i]);
            if (i == end) {
                steps++;
                end = reach;
                if (end >= n - 1)
                    break;
            }
        }
        return steps;
    }
}
```

## Java · 将跳跃次数看成逐层扩张的距离

区间内保存这一跳首次到达的下标，扫描它们能够扩张到的最远位置，再整体换到下一层。任一位置直接覆盖终点时立即返回当前层数加一，因为层次顺序保证没有更短的路径。题目保证终点可达。每个下标只访问一次，时间 O(n)，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public int jump(int[] nums) {
        int last = nums.length - 1, l = 0, r = 0, steps = 0;
        while (r < last) {
            int next = r;
            ++steps;
            for (int i = l; i <= r; ++i) {
                if (i + nums[i] >= last) return steps;
                next = Math.max(next, i + nums[i]);
            }
            l = r + 1;
            r = next;
        }
        return steps;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 1,254 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 45` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

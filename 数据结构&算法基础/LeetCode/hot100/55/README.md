# 55. 跳跃游戏

Hot 100 · 第 78 题 · 贪心算法

中等 · 算法 · [原题](https://leetcode.cn/problems/jump-game/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../121/README.md) · [下一题](../45/README.md)

从数组首位出发，判断能否跳到最后一个位置。

**数据范围与要求**　有 1 到 10,000 个位置，每项为 0 到 100,000，表示从该位置可跳的最远距离。只判断能否到达末尾，长度为 1 时起点就是终点。

Python 3 本次推荐[对照解](alternative.py)。与内存击败率最高的版本相比，时间击败率高 43.36 个百分点，内存击败率低 36.51 个百分点。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[基础解](Solution.java)。与内存击败率最高的版本相比，时间击败率高 4.45 个百分点，内存击败率低 47.03 个百分点。若优先内存，可看[对照解](Alternative.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/jump-game/submissions/764030220/) | 178/178 | 22 ms | 54.89% | 20.1 MB | 45.24% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/jump-game/submissions/764032019/) | 178/178 | 10 ms | 98.25% | 20.4 MB | 8.73% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/jump-game/submissions/764169777/) | 178/178 | 0 ms | 100.00% | 51.2 MB | 41.35% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/jump-game/submissions/764232419/) | 178/178 | 0 ms | 100.00% | 51.1 MB | 77.67% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/jump-game/submissions/764169825/) | 178/178 | 1 ms | 100.00% | 47.3 MB | 17.27% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/jump-game/submissions/764232467/) | 178/178 | 2 ms | 95.55% | 47.1 MB | 64.29% |

</div>

## 维护连续可到达区间的右端

用 reach 记录已扫描位置能覆盖的最远下标。扫描到 i 时，若 i 超出 reach 则存在无法跨过的空隙，否则用 i+nums[i] 扩展边界。

### 手推一例

输入为 `nums = [2,0,1,0,4]`。

输出 `false`。

起点最多到达下标 2，从那里可以前进到 3。下标 3 的步长是 0，最远位置无法再扩大，最后一个元素虽然很大，却始终到不了。

### 为什么成立

题目允许跳任意不超过上限的步数，因此已能到达的位置构成连续前缀。若某处第一次落在边界外，之前任何起点都不能跳到它或越过它。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

零步长位置未必会阻断路径，例如 [2,0,1] 能从首位越过零。单元素数组已经到达终点。

### 如何选解法

只判断能否到达终点，可以维护从起点能覆盖的最远位置，首次越出覆盖区间就失败。反向扫描时也可以把目标更新为当前能接上后续路径的最左位置。两种解法都只需一个边界，无须建立每个位置的可达表。

### Python 3 · 基础解

```python
class Solution:
    def canJump(self, nums):
        reach = 0
        for i, jump in enumerate(nums):
            if i > reach:
                return False
            reach = max(reach, i + jump)
            if reach >= len(nums) - 1:
                return True
        return False
```

## 从末尾反推最近的可达位置

把末尾视为第一个可到达终点的位置。从右向左扫描，只要当前位置可以一步到达已经记录的位置，就把目标左移到当前下标。

在已扫描的后缀中，目标始终是最靠左的可行位置。若一步连它都够不到，也不可能直接跳到更右边的可行位置。

时间为 O(n)，辅助空间为 O(1)。只比较步长是否足够，不必穷举所有跳法。数组只有一个值时不需要起跳。

### Python 3 · 对照解

```python
class Solution:
    def canJump(self, nums):
        goal = len(nums) - 1
        for i in range(goal - 1, -1, -1):
            if nums[i] >= goal - i:
                goal = i
        return goal == 0
```

## C++ 与 Java 的实现细节

从后向前维护可以抵达终点的最左位置。当前跳跃范围能碰到这一位置，就把可达边界提前。时间 O(n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    bool canJump(vector<int>& nums) {
        int last = nums.size() - 1;
        for (int i = last - 1; i >= 0; i--)
            if (i + nums[i] >= last) last = i;
        return last == 0;
    }
};
```

## C++ · 向右维护可到达的最远下标

已经到达的位置构成从零开始的一段连续区间。扫描到每个可达位置时，用当前位置能跳到的最远下标扩张区间。下标超过区间右端说明不能再前进，到达终点则立即成功。时间 O(n)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    bool canJump(vector<int>& nums) {
        int n = nums.size(), far = 0;
        for (int i = 0; i <= far; i++) {
            far = max(far, i + nums[i]);
            if (far >= n - 1) return true;
        }
        return false;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public boolean canJump(int[] nums) {
        int last = nums.length - 1;
        for (int i = last - 1; i >= 0; i--)
            if (i + nums[i] >= last)
                last = i;
        return last == 0;
    }
}
```

## Java · 向右维护可到达的最远下标

已经到达的位置构成从零开始的一段连续区间。扫描到每个可达位置时，用当前位置能跳到的最远下标扩张区间。下标超过区间右端说明不能再前进，到达终点则立即成功。时间 O(n)，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public boolean canJump(int[] nums) {
        int n = nums.length, far = 0;
        for (int i = 0; i <= far; i++) {
            far = Math.max(far, i + nums[i]);
            if (far >= n - 1) return true;
        }
        return false;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,279 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 55` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

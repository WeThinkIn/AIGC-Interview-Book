# 55. 跳跃游戏

中等 · 算法 · [原题](https://leetcode.cn/problems/jump-game/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../54/README.md) · [下一题](../56/README.md)

从数组首位开始，每个元素给出该处最大前进步长，判断能否到达末尾。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/jump-game/submissions/764030220/) | 178/178 | 22 ms | 54.89% | 20.1 MB | 45.24% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/jump-game/submissions/764032019/) | 178/178 | 10 ms | 98.25% | 20.4 MB | 8.73% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/jump-game/submissions/764169777/) | 178/178 | 0 ms | 100.00% | 51.2 MB | 41.35% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/jump-game/submissions/764169825/) | 178/178 | 1 ms | 100.00% | 47.3 MB | 17.27% |

</div>

## 维护连续可到达区间的右端

用 reach 记录已扫描位置能覆盖的最远下标。扫描到 i 时，若 i 超出 reach 则存在无法跨过的空隙，否则用 i+nums[i] 扩展边界。

### 为什么成立

题目允许跳任意不超过上限的步数，因此已能到达的位置构成连续前缀。若某处第一次落在边界外，之前任何起点都不能跳到它或越过它。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

零步长位置未必会阻断路径，例如 [2,0,1] 能从首位越过零。单元素数组已经到达终点。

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

### C++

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

### Java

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

## 本地复核

基础解 通过 2 + 45 组、对照解 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

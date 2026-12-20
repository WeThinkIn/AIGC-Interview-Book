# 198. 打家劫舍

Hot 100 · 第 83 题 · 动态规划

中等 · 算法 · [原题](https://leetcode.cn/problems/house-robber/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../118/README.md) · [下一题](../279/README.md)

从一排房屋中选取若干互不相邻的位置，使金额总和最大。

**数据范围与要求**　沿街有 1 到 100 间房，每间金额为 0 到 400。不能选择相邻的两间。首尾并不额外相邻。

Python 3 本次推荐[对照解](variant.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[对照解](Alternative.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/house-robber/submissions/764030441/) | 70/70 | 0 ms | 100.00% | 19 MB | 87.11% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/house-robber/submissions/764235336/) | 70/70 | 0 ms | 100.00% | 18.9 MB | 99.78% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/house-robber/submissions/764173193/) | 70/70 | 0 ms | 100.00% | 9.9 MB | 90.21% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/house-robber/submissions/764235365/) | 70/70 | 0 ms | 100.00% | 9.8 MB | 98.33% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/house-robber/submissions/764173234/) | 70/70 | 0 ms | 100.00% | 42.2 MB | 42.67% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/house-robber/submissions/764235398/) | 70/70 | 0 ms | 100.00% | 41.9 MB | 91.56% |

</div>

## 跳过当前房屋或隔一间接上收益

维护处理到前一间、前两间房屋时各自能获得的最高金额。遇到当前金额 x，比较不取当前房屋的旧答案和取当前房屋时的隔位答案加 x。

### 手推一例

输入为 `nums = [2,1,1,2]`。

输出 `4`。

前两间最多取 2。处理第三间时可取第一间和第三间，总额为 3。处理第四间时，跳过第三间，把第四间的 2 与前两间的最优值相加，得到 4。

### 为什么成立

任意可行方案必然属于取当前房屋或不取这两类。取时前一间被排除，前面的部分可以独立最优。不取时直接沿用前一段最优值。两者取大即可。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

不能简单比较所有奇数位与偶数位的和。例如 [2,1,1,2] 同时选两端得到 4，高于两组奇偶位和。

### 如何选解法

只求最大金额时，保留上一个和上上个前缀的最优值就够了。还可以把新一间房带来的收益增量作为状态。若要还原具体偷了哪些房屋，就要记录选择或重新计算部分状态，原来的常数空间结论只涵盖数值答案。

### Python 3 · 基础解

```python
class Solution:
    def rob(self, nums):
        older = prev = 0
        for value in nums:
            older, prev = prev, max(prev, older + value)
        return prev
```

## Python 3 · 只保存新房屋能带来的收益增量

令 Dᵢ 为考虑第 i 间之后的最优收益，差值 gᵢ=Dᵢ−Dᵢ₋₁。若选这一间，就必须放弃前一间带来的增量，因此 gᵢ=max(0,nums[i]−gᵢ₋₁)。把所有增量相加就得到最终收益。时间 O(n)，辅助空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def rob(self, nums):
        gain = best = 0
        for x in nums:
            gain = x - gain if x > gain else 0
            best += gain
        return best
```

## C++ 与 Java 的实现细节

处理第 i 个房屋时，只比较跳过它的历史最优和取它后加上前两间之前的最优。只保留两个历史量，时间 O(n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    int rob(vector<int>& nums) {
        int prev = 0, best = 0;
        for (int x : nums) {
            int next = max(best, prev + x);
            prev = best;
            best = next;
        }
        return best;
    }
};
```

## C++ · 只保存新房屋能带来的收益增量

令 Dᵢ 为考虑第 i 间之后的最优收益，差值 gᵢ=Dᵢ−Dᵢ₋₁。若选这一间，就必须放弃前一间带来的增量，因此 gᵢ=max(0,nums[i]−gᵢ₋₁)。把所有增量相加就得到最终收益。时间 O(n)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    int rob(vector<int>& nums) {
        int gain = 0, best = 0;
        for (int x : nums) {
            gain = max(0, x - gain);
            best += gain;
        }
        return best;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int rob(int[] nums) {
        int prev = 0, best = 0;
        for (int x : nums) {
            int next = Math.max(best, prev + x);
            prev = best;
            best = next;
        }
        return best;
    }
}
```

## Java · 只保存新房屋能带来的收益增量

令 Dᵢ 为考虑第 i 间之后的最优收益，差值 gᵢ=Dᵢ−Dᵢ₋₁。若选这一间，就必须放弃前一间带来的增量，因此 gᵢ=max(0,nums[i]−gᵢ₋₁)。把所有增量相加就得到最终收益。时间 O(n)，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public int rob(int[] nums) {
        int gain = 0, best = 0;
        for (int x : nums) {
            gain = Math.max(0, x - gain);
            best += gain;
        }
        return best;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,279 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 198` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

# 152. 乘积最大子数组

Hot 100 · 第 88 题 · 动态规划

中等 · 算法 · [原题](https://leetcode.cn/problems/maximum-product-subarray/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../300/README.md) · [下一题](../416/README.md)

求数组中乘积最大的连续子数组，返回它的乘积。

**数据范围与要求**　有 1 到 20,000 个整数，每项取值为 −10 到 10。选择非空连续区间。题目保证任何子数组的乘积都可用有符号 32 位整数表示。

Python 3 本次推荐[对照解](variant.py)。与内存击败率最高的版本相比，时间击败率高 0.47 个百分点，内存击败率低 11.84 个百分点。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[对照解](Alternative.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/maximum-product-subarray/submissions/764030733/) | 192/192 | 3 ms | 97.02% | 19.4 MB | 98.90% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/maximum-product-subarray/submissions/764234920/) | 192/192 | 2 ms | 97.48% | 19.5 MB | 87.06% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/maximum-product-subarray/submissions/764172699/) | 192/192 | 0 ms | 100.00% | 17.5 MB | 71.22% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/maximum-product-subarray/submissions/764234951/) | 192/192 | 0 ms | 100.00% | 17.5 MB | 71.26% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/maximum-product-subarray/submissions/764172742/) | 192/192 | 2 ms | 92.37% | 46.6 MB | 27.14% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/maximum-product-subarray/submissions/764234988/) | 192/192 | 1 ms | 99.60% | 46.4 MB | 63.52% |

</div>

## 同时保留最大与最小的结尾乘积

每一步分别保存以上一位置结尾的最大、最小乘积。当前值为负时，先交换二者，因为乘以负数会翻转大小关系。然后在延长旧段与仅取当前值之间更新。

### 手推一例

输入为 `nums = [-2,3,-4]`。

输出 `24`。

读完前两项时，以 3 结尾的最大积为 3，最小积为 −6。遇到 −4 后，原最小积乘以它得到 24。只保存最大积会丢掉这条路径。

### 为什么成立

所有以当前位置结束的乘积都来自前一位置的某个乘积乘以当前数，或当前数本身。乘法单调或反向单调，所以只需要两个极值。对每个位置的局部最大值再取全局最大。

时间复杂度为 `O(n)`，辅助空间为 `O(1) 个整数`。

### 边界条件

只维护最大值会漏掉两个负数相乘的情况，例如 [−2,3,−4]。遇到零时递推自然允许下一步重新开始。

### 如何选解法

负数会使最大和最小乘积互换角色，两个状态都要保留。也可以按零划分区间，比较从两端开始的连续乘积。后一种推理依赖非零整数绝对值至少为 1。若把输入改成含小数的序列，应重新分析该条件。

### Python 3 · 基础解

```python
class Solution:
    def maxProduct(self, nums):
        high = low = 1
        best = nums[0]
        for x in nums:
            if x < 0:
                high, low = low, high
            high = max(x, x * high)
            low = min(x, x * low)
            if high > best:
                best = high
        return best
```

## Python 3 · 同时累计无零区间的前缀积和后缀积

零把数组分成多个连续区间，扫描时遇到零就重新累计。区间内每个整数的绝对值至少为 1。负数有偶数个时，整段乘积已经最大。负数有奇数个且区间长度大于 1 时，要得到最大正积，可以舍去从开头到第一个负数的部分，或从最后一个负数到末尾的部分，再比较非空的候选。这两种候选分别是后缀和前缀。每步都更新最大值，因此也能处理单个负数或零。时间 O(n)，辅助空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def maxProduct(self, nums):
        best = nums[0]
        left = right = 1
        for a, b in zip(nums, reversed(nums)):
            left = (left or 1) * a
            right = (right or 1) * b
            if left > best:
                best = left
            if right > best:
                best = right
        return best
```

## C++ 与 Java 的实现细节

遇到负数时最小乘积可能变成新的最大乘积，所以同时保存两端极值，并与当前值单独成段比较。时间 O(n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    int maxProduct(vector<int>& nums) {
        int low = 1, high = 1, best = INT_MIN;
        for (int x : nums) {
            int u = low * x, v = high * x;
            low = min(x, min(u, v));
            high = max(x, max(u, v));
            best = max(best, high);
        }
        return best;
    }
};
```

## C++ · 同时累计无零区间的前缀积和后缀积

零把数组分成多个连续区间，扫描时遇到零就重新累计。区间内每个整数的绝对值至少为 1。负数有偶数个时，整段乘积已经最大。负数有奇数个且区间长度大于 1 时，要得到最大正积，可以舍去从开头到第一个负数的部分，或从最后一个负数到末尾的部分，再比较非空的候选。这两种候选分别是后缀和前缀。每步都更新最大值，因此也能处理单个负数或零。时间 O(n)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    int maxProduct(vector<int>& nums) {
        int n = nums.size(), left = 1, right = 1, answer = nums[0];
        for (int i = 0; i < n; i++) {
            if (left == 0) left = 1;
            if (right == 0) right = 1;
            left *= nums[i];
            right *= nums[n - 1 - i];
            answer = max(answer, max(left, right));
        }
        return answer;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int maxProduct(int[] nums) {
        int low = 1, high = 1, best = Integer.MIN_VALUE;
        for (int x : nums) {
            int u = low * x, v = high * x;
            low = Math.min(x, Math.min(u, v));
            high = Math.max(x, Math.max(u, v));
            best = Math.max(best, high);
        }
        return best;
    }
}
```

## Java · 同时累计无零区间的前缀积和后缀积

零把数组分成多个连续区间，扫描时遇到零就重新累计。区间内每个整数的绝对值至少为 1。负数有偶数个时，整段乘积已经最大。负数有奇数个且区间长度大于 1 时，要得到最大正积，可以舍去从开头到第一个负数的部分，或从最后一个负数到末尾的部分，再比较非空的候选。这两种候选分别是后缀和前缀。每步都更新最大值，因此也能处理单个负数或零。时间 O(n)，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public int maxProduct(int[] nums) {
        int n = nums.length, left = 1, right = 1, answer = nums[0];
        for (int i = 0; i < n; i++) {
            if (left == 0) left = 1;
            if (right == 0) right = 1;
            left *= nums[i];
            right *= nums[n - 1 - i];
            answer = Math.max(answer, Math.max(left, right));
        }
        return answer;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 10 组、C++ · 对照解 通过 2 + 10 组、Java · 基础解 通过 2 + 10 组、Java · 对照解 通过 2 + 10 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,279 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 152` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

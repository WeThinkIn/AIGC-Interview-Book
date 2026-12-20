# 215. 数组中的第K个最大元素

Hot 100 · 第 74 题 · 堆

中等 · 算法 · [原题](https://leetcode.cn/problems/kth-largest-element-in-an-array/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../84/README.md) · [下一题](../347/README.md)

找出数组中按降序排列的第 k 项。

**数据范围与要求**　数组长度为 1 到 100,000，元素在 −10,000 到 10,000 之间。k 从 1 取到数组长度，重复元素各占一个名次。题目要求线性时间。

Python 3 本次推荐[基础解](main.py)。与内存击败率最高的版本相比，时间击败率高 60.72 个百分点，内存击败率低 30.38 个百分点。若优先内存，可看[对照解](alternative.py)。

C++ 本次推荐[对照解](alternative.cpp)。与内存击败率最高的版本相比，时间击败率高 5.76 个百分点，内存击败率低 58.56 个百分点。若优先内存，可看[基础解](solution.cpp)。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/kth-largest-element-in-an-array/submissions/764026040/) | 47/47 | 26 ms | 99.88% | 30.8 MB | 26.13% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/kth-largest-element-in-an-array/submissions/764026683/) | 47/47 | 100 ms | 39.16% | 30.6 MB | 56.52% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/kth-largest-element-in-an-array/submissions/764166513/) | 47/47 | 4 ms | 90.31% | 67.4 MB | 98.88% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/kth-largest-element-in-an-array/submissions/764228694/) | 47/47 | 2 ms | 96.07% | 68.8 MB | 40.32% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/kth-largest-element-in-an-array/submissions/764166577/) | 47/47 | 3 ms | 99.93% | 73.3 MB | 76.53% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/kth-largest-element-in-an-array/submissions/764228746/) | 47/47 | 6 ms | 85.06% | 74.7 MB | 40.04% |

</div>

## 密集值域计数，稀疏值域二分

先找最小值和最大值。若 k 是首尾名次，直接返回对应极值。其余情况设 U = max(nums) − min(nums) + 1。值域较紧时，每个整数占一个桶，从大到小累计名次。例如 [9, 4, 9, 5] 的第 2 大仍是 9，频次为 2 的第一个桶已覆盖所求名次。

值域远比数组长时，改为二分整数值。对候选值 x 统计不小于它的元素个数。数量至少为 k 就能提高下界，否则要降低上界。

### 手推一例

输入为 `nums = [4,9,2,9,6]`，`k = 3`。

输出 `6`。

降序排列时两个 9 分别占用第一、第二名。跳过这一整个频次桶之后，还需要找一个数，下一个非空桶是 6。

### 为什么成立

计数分支中，减去一个桶的频次等于跳过这一整段等值名次，首次使剩余名次不大于零的桶即答案。二分分支的谓词随 x 单调地从真变假，最大的真值正好是第 k 大。中点向上取整，保证只剩相邻两值时仍能缩小区间。

时间复杂度为 `题设范围内 O(n)`，辅助空间为 `计数 O(U)，二分 O(1)`。

计数需要 O(n+U) 时间、O(U) 空间。值域二分需要 O(n log U) 时间和常数空间。题设给出 U ≤ 20,001，二分最多 15 轮。U > 64n 是实现中切换策略的经验阈值，只影响常数。若取消值域上限，应重新分析。另附原地三路选择，固定三数取中在特定排列下仍可能退化到平方时间。

### 边界条件

用集合去重会改变名次。测试逐项对比排序参考，覆盖重复值、负数、极值、升降序、跨度很大的小数组和 100,000 个元素的输入。

### 如何选解法

计数法在本题给定的小整数范围内有确定的 O(n+U) 时间，U 是实际值域大小。若要求在任意值域都保证最坏线性时间，应使用确定性线性选择，例如五个元素一组的中位数的中位数算法。随机快选和标准库选择通常很快，但平均线性与最坏线性需要区分。

### Python 3 · 基础解

```python
class Solution:
    def findKthLargest(self, nums: list[int], k: int) -> int:
        low, high = min(nums), max(nums)
        if k == 1:
            return high
        if k == len(nums):
            return low

        span = high - low + 1
        if span > 64 * len(nums):
            # 值域稀疏时，找出至少有 k 个数不小于它的最大整数。
            while low < high:
                mid = (low + high + 1) // 2
                if sum(value >= mid for value in nums) >= k:
                    low = mid
                else:
                    high = mid - 1
            return low

        counts = [0] * span
        for value in nums:
            counts[value - low] += 1
        for offset in range(span - 1, -1, -1):
            k -= counts[offset]
            if k <= 0:
                return low + offset
```

## 原地三路划分

以首、中、尾三个值的中位数为枢轴，把数组划分成小于、等于、大于枢轴的三段。目标秩落在等值区间时直接返回，否则只缩小需要继续处理的范围。划分平衡时总时间 O(n)，最坏 O(n²)，辅助空间 O(1)，会修改输入。

### Python 3 · 对照解

```python
class Solution:
    def findKthLargest(self, nums: list[int], k: int) -> int:
        target = len(nums) - k
        left, right = 0, len(nums) - 1
        while left <= right:
            middle = (left + right) >> 1
            a, b, c = nums[left], nums[middle], nums[right]
            if a > b:
                a, b = b, a
            if b > c:
                b, c = c, b
            if a > b:
                a, b = b, a
            pivot = b
            low, scan, high = left, left, right
            while scan <= high:
                value = nums[scan]
                if value < pivot:
                    nums[low], nums[scan] = value, nums[low]
                    low += 1
                    scan += 1
                elif value > pivot:
                    nums[scan], nums[high] = nums[high], value
                    high -= 1
                else:
                    scan += 1
            if target < low:
                right = low - 1
            elif target > high:
                left = high + 1
            else:
                return pivot
```

## C++ 与 Java 的实现细节

C++ 用 nth_element 原地选择，平均 O(n) 时间。Java 利用题目给定的有限值域，将频数从大到小扣除，时间 O(n+R)，空间 O(R)，R 为最大值与最小值之间的整数个数。

### C++ · 基础解

```cpp
class Solution {
public:
    int findKthLargest(vector<int>& nums, int k) {
        auto pos = nums.end() - k;
        nth_element(nums.begin(), pos, nums.end());
        return *pos;
    }
};
```

## C++ · 按实际值域倒序累计频数

先找最小值和最大值，再为它们之间的每个整数计数。由大到小从 k 中减去完整频次，第一次使剩余名次不大于零的值就是答案。重复元素按实际出现次数计入。设值域宽度为 U，时间 O(n+U)，辅助空间 O(U)，不改动原数组。

### C++ · 对照解

```cpp
class Solution {
public:
    int findKthLargest(vector<int>& nums, int k) {
        auto ends = minmax_element(nums.begin(), nums.end());
        int lo = *ends.first, hi = *ends.second;
        vector<int> count(hi - lo + 1);
        for (int x : nums)
            ++count[x - lo];
        for (int x = hi; x >= lo; --x)
            if ((k -= count[x - lo]) <= 0) return x;
        return lo;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int findKthLargest(int[] nums, int k) {
        int min = nums[0], max = nums[0];
        for (int x : nums) {
            min = Math.min(min, x);
            max = Math.max(max, x);
        }
        int[] freq = new int[max - min + 1];
        for (int x : nums) freq[x - min]++;
        for (int i = freq.length - 1; i >= 0; i--)
            if ((k -= freq[i]) <= 0)
                return min + i;
        return min;
    }
}
```

## Java · 随机选取主元并进行三路划分

将区间划分为大于、等于、小于主元的三段。若第 k 大落在相等段中，可以立即返回，否则只继续处理包含目标名次的一段。随机化使期望时间为 O(n)，最坏 O(n²)。迭代写法只需 O(1) 辅助空间，会重排输入数组。

### Java · 对照解

```java
class Solution {
    public int findKthLargest(int[] nums, int k) {
        int lo = 0, hi = nums.length - 1, index = k - 1;
        while (lo < hi) {
            int pivot = nums[java.util.concurrent.ThreadLocalRandom.current().nextInt(lo, hi + 1)];
            int a = lo, b = hi, i = lo;
            while (i <= b) {
                if (nums[i] > pivot) {
                    int x = nums[i];
                    nums[i++] = nums[a];
                    nums[a++] = x;
                } else if (nums[i] < pivot) {
                    int x = nums[i];
                    nums[i] = nums[b];
                    nums[b--] = x;
                } else
                    i++;
            }
            if (index < a)
                hi = a - 1;
            else if (index > b)
                lo = b + 1;
            else
                return pivot;
        }
        return nums[lo];
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 10 组、C++ · 对照解 通过 2 + 10 组、Java · 基础解 通过 2 + 10 组、Java · 对照解 通过 2 + 10 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 21,324 组输入用于[专项测试](../check_ordered.py)。在 Hot 100 目录运行 `python3 -B check_ordered.py --only 215` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

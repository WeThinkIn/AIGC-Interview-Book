# 215. 数组中的第K个最大元素

[力扣中国站原题](https://leetcode.cn/problems/kth-largest-element-in-an-array/) · 中等 · 堆 · [主实现](solution.py) · [对照实现](alternative.py) · [同类题](../../Hot100.md)

本次实测优先选用[主实现](solution.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/kth-largest-element-in-an-array/submissions/764026040/)已核对 47/47 个用例。运行时间 26 ms，击败 **99.88%**，内存 30.8 MB，击败 26.13%。 [查看同语言对比](../../官方判题.md)

从允许重复的整数数组中取按降序排列的第 `k` 项，重复值各占一个名次。题目把值限制在 −10,000 到 10,000 之间。

## 密集值域计数，稀疏值域二分

先找最小值和最大值。若 `k` 是首尾名次，直接返回对应极值。其余情况设 `U = max(nums) − min(nums) + 1`。值域较紧时，每个整数占一个桶，从大到小累计名次。例如 `[9, 4, 9, 5]` 的第 2 大仍是 9，频次为 2 的第一个桶已覆盖所求名次。

值域远比数组长时，改为二分整数值。对候选值 `x` 统计不小于它的元素个数。数量至少为 `k` 就能提高下界，否则要降低上界。

## 为什么成立

计数分支中，减去一个桶的频次等于跳过这一整段等值名次，首次使剩余名次不大于零的桶即答案。二分分支的谓词随 `x` 单调地从真变假，最大的真值正好是第 `k` 大。中点向上取整，保证只剩相邻两值时仍能缩小区间。

## Python 3 实现

完整实现可直接在对应题目的 Python 3 编辑器中使用。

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

时间复杂度为 `题设范围内 O(n)`，辅助空间为 `计数 O(U)，二分 O(1)`。

计数需要 `O(n+U)` 时间、`O(U)` 空间。值域二分需要 `O(n log U)` 时间和常数空间。题设给出 `U ≤ 20,001`，二分最多 15 轮。`U > 64n` 是实现中切换策略的经验阈值，只影响常数。若取消值域上限，应重新分析。另附原地三路选择，固定三数取中在特定排列下仍可能退化到平方时间。

可对照[另一种写法](alternative.py)，三路划分原地选择，会改写输入。 该版本的[官方记录](https://leetcode.cn/problems/kth-largest-element-in-an-array/submissions/764026683/)显示运行时间击败 39.16%，内存击败 56.52%。

## 对照实现 · 原地三路划分

以首、中、尾三个值的中位数为枢轴，把数组划分成小于、等于、大于枢轴的三段。目标秩落在等值区间时直接返回，否则只缩小需要继续处理的范围。划分平衡时总时间 O(n)，最坏 O(n²)，辅助空间 O(1)，会修改输入。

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

## 边界与验证

用集合去重会改变名次。测试逐项对比排序参考，覆盖重复值、负数、极值、升降序、跨度很大的小数组和 100,000 个元素的输入。

主实现已通过本地测试。力扣中国站官方通过。 [提交 764026040](https://leetcode.cn/problems/kth-largest-element-in-an-array/submissions/764026040/) 的运行时间击败 99.88%，内存击败 26.13%。 [查看验证记录](verification.json)

[回到题解目录](../../README.md) · [两种实现的本地对比](../../本地对比.md) · [复习相关原理](../../../03_排序查找哈希高频考点.md#q-010)

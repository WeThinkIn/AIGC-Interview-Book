# 324. 摆动排序 II

[力扣中国站原题](https://leetcode.cn/problems/wiggle-sort-ii/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/wiggle-sort-ii/submissions/764145803/)已核对 52/52 个用例。运行时间 3 ms，击败 **92.90%**，内存 20.3 MB，击败 75.48%。 [查看同语言对比](../../官方判题.md)

原地重排整数，使相邻关系严格按小、大、小、大交替。

## 从大到小依次填峰位和谷位

用计数桶从大到小取值。先依次填入所有奇数下标作为峰，再用较小一半从大到小填偶数下标作为谷。

## 为什么成立

同一峰两侧的谷中，左谷较大。两者在降序序列中相隔峰位总数，若相等就有过多相同值。奇数长度时，能多出现一次的值只能占据全部谷位，因此也不会跨越峰谷边界。

## Python 3 实现

```python
class Solution:
    def wiggleSort(self, nums):
        counts = [0] * 5001
        for x in nums:
            counts[x] += 1
        v = 5000
        for start in (1, 0):
            for i in range(start, len(nums), 2):
                while not counts[v]:
                    v -= 1
                nums[i] = v
                counts[v] -= 1
```

时间为 O(n+U)，U 为值域大小，辅助空间为 O(U)，题设 U 为 5001。

## 对照实现 · 倒序排列后分片交错写回

把较大的半段倒序放入奇数下标，较小的半段倒序放入偶数下标。借助切片批量写回原数组。

每个峰值与左侧谷值在降序数组中相距 ⌊n/2⌋ 位，右侧谷值不大于左侧谷值。若左谷与峰相等，至少有 ⌊n/2⌋+1 个相同元素。偶数长度无解，奇数长度只能把这些元素全部放到谷位且其余都更大，此时前半段恰好全是更大的值，也不会相等。

时间为 O(n log n)，辅助空间为 O(n)。输入保证有解。比较排序可省去扫描固定值域的工作，但会增加排序、切片的临时存储，未实现进阶的原地常数空间。

```python
class Solution:
    def wiggleSort(self, nums):
        a = sorted(nums, reverse=True)
        p = len(nums) // 2
        nums[1::2] = a[:p]
        nums[::2] = a[p:]
```

## 边界与验证

题目保证存在可行排列且值在 0 到 5000 之间。两半都要按同一降序填，避免中位数挤在相邻位置。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 分治 · 快速选择

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

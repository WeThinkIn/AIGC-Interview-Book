# 330. 按要求补齐数组

[力扣中国站原题](https://leetcode.cn/problems/patching-array/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/patching-array/submissions/764146019/)已核对 150/150 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 61.97%。 [查看同语言对比](../../官方判题.md)

向升序正整数数组补入尽量少的数，使一到 n 都可表示为子集和。

## 维护首个尚未能表示的正数

若已能表示零至 miss−1，读入不超过 miss 的数 x 后就能把范围扩展至 miss+x−1。下一个数过大时直接补入 miss。

## 为什么成立

出现缺口时，剩余原数都太大，任何可行方案都须补入一个不超过 miss 的数。其中 miss 能将连续范围扩展得最远，因此替换成它不会增加后续需要的补入次数。

## Python 3 实现

```python
class Solution:
    def minPatches(self, nums, n):
        miss = 1
        i = added = 0
        while miss <= n:
            if i < len(nums) and nums[i] <= miss:
                miss += nums[i]
                i += 1
            else:
                miss *= 2
                added += 1
        return added
```

时间为 O(m+log n)，m 为数组长度，辅助空间为 O(1)。

## 对照实现 · 以二进制位数合并连续补数操作

维护最小尚未覆盖的正整数 r。若下一个数 x 太大，每次补 r 都能让覆盖上界翻倍。直接求让 r 达到 min(x,n+1) 所需的翻倍次数。

补入大于 r 的数不能覆盖当前缺口，补入小于 r 的数扩展范围更小。连续补 k 次后缺口为 r·2ᵏ，达到上界 U 的最小次数是 ⌊(U−1)/r⌋ 的二进制位数。

时间为 O(m)，m 为数组长度，按固定宽度整数计，辅助空间为 O(1)。输入耗尽后仍有缺口时，以 n+1 为目标再合并一次。二进制位数在整除及刚好达到二次幂的边界也适用。

```python
class Solution:
    def minPatches(self, nums, n):
        end = n + 1
        reach = 1
        patches = 0
        for x in nums:
            if reach >= end:
                return patches
            if x > reach:
                gap = (min(x, end) - 1) // reach
                count = gap.bit_length()
                reach <<= count
                patches += count
                if reach >= end:
                    return patches
            reach += x
        if reach < end:
            patches += (n // reach).bit_length()
        return patches
```

## 边界与验证

已知范围包含零对应的空集。miss 超过目标后就可以停止，不必耗尽原数组。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

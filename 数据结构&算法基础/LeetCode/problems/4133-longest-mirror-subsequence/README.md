# 4133. 最长镜像子序列

[力扣中国站原题](https://leetcode.cn/problems/longest-mirror-subsequence/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/4101-4200.md)

从数组中选出最长的子序列，让前半段与后半段的和相等。长度为奇数时跳过正中间的元素。

## 前后缀分别记录每种长度能凑出的和

每个数先加 20，负数就能用非负的位移表示。把恰好选 k 个元素能凑出的所有和写进一个整数，第 s 位为 1 表示能凑出 s。加入新值 x 时，把原来选 k−1 个数的位集合左移 x+20 位，再与选 k 个数的旧集合取并集。先存好后缀表，再从左向右维护前缀。

## 为什么成立

偶数长度的答案有一个分界线，奇数长度的答案有一个中点。枚举二者时，左右各选 k 个数，只有两个集合按位与非零，才有相等的和。相同的选取个数使两边都增加 20k，不影响判定。令 L 为表示 0 到 40n 所需的机器字数，位移和按位与最多处理 L 个字。

## Python 3 实现

```python
class Solution:
    def longestMirrorSubsequence(self, nums: list[int]) -> int:
        n = len(nums)
        # 选取的个数相同时，每个数加 20 不会改变两边和是否相等。
        suffix = [None] * (n + 1)
        suffix[n] = [1]
        for i in range(n - 1, -1, -1):
            shift = nums[i] + 20
            old = suffix[i + 1]
            row = old + [0]
            for k, bits in enumerate(old, 1):
                row[k] |= bits << shift
            suffix[i] = row

        left = [1]
        best = 1
        for i, value in enumerate(nums):
            # 偶数长度以 i 为右半起点，奇数长度让 i 成为中点。
            for k in range(min(i, n - i), (best - 1) // 2, -1):
                if i + k < n and left[k] & suffix[i + 1][k]:
                    best = max(best, 2 * k + 1)
                    break
                if left[k] & suffix[i][k]:
                    best = max(best, 2 * k)
                    break
            left.append(0)
            for k in range(i + 1, 0, -1):
                left[k] |= left[k - 1] << (value + 20)
        return best
```

时间为 O(n² L)，辅助空间为 O(n² L) 个机器字。

## 边界与验证

对 [1, 9, 1] 必须允许跳过中点 9，答案为 3。前缀按 k 从大到小更新，防止同一个元素用两次。

本地通过 3 组公开输入和 502 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

# 440. 字典序的第K小数字

[力扣中国站原题](https://leetcode.cn/problems/k-th-smallest-in-lexicographical-order/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/k-th-smallest-in-lexicographical-order/submissions/764146945/)已核对 70/70 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 76.97%。 [查看同语言对比](../../官方判题.md)

找出一到 n 按字典序排序后的第 k 个整数。

## 按前缀子树大小跳过整段数字

从前缀一开始，逐层统计具有该前缀的数。若整棵子树都排在目标之前，就跳到下一个同层前缀，否则消耗当前根并进入最小孩子。

## 为什么成立

同一前缀的所有数字在字典序中连续。延长一位时，该层范围的两个端点都乘以十，再按 n 截断，所求数量就是整段长度。

## Python 3 实现

```python
class Solution:
    def findKthNumber(self, n, k):
        prefix = 1
        k -= 1
        while k:
            lo, hi = prefix, prefix + 1
            count = 0
            while lo <= n:
                count += min(hi, n + 1) - lo
                lo *= 10
                hi *= 10
            if count <= k:
                prefix += 1
                k -= count
            else:
                prefix *= 10
                k -= 1
        return prefix
```

时间为 O(log² n)，辅助空间为 O(1)。

## 对照实现 · 先计完整十进制层，再补不完整末层

将当前前缀的所有后代按长度分层。完整一层含一个十次幂数量的数，只有最后一层可能被上界截断。比较排名与子树大小决定深入还是跳过。

同一前缀下的数字在字典序中连续，且前缀自身是第一项。跳过时扣除整棵子树的大小，深入时只扣前缀自身，目标的相对排名保持一致。

时间为 O(log²(n+1))，辅助空间为 O(1)。初始排名先减一，目标恰在当前前缀时直接结束。若没有不完整层则无需补计。

```python
class Solution:
    def findKthNumber(self, n, k):
        prefix = 1
        k -= 1
        while k:
            start = prefix
            width = 1
            count = 0
            while start + width - 1 <= n:
                count += width
                start *= 10
                width *= 10
            if start <= n:
                count += n - start + 1
            if count <= k:
                k -= count
                prefix += 1
            else:
                prefix *= 10
                k -= 1
        return prefix
```

## 边界与验证

k 先减一变成还需移动的步数。半开区间右端点要用 n+1，避免漏算 n。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字典树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

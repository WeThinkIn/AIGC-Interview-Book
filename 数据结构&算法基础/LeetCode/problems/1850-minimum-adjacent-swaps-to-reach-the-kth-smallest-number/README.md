# 1850. 邻位交换的最小次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-adjacent-swaps-to-reach-the-kth-smallest-number/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

求与原数字串有相同数位且严格更大的第 k 小排列，并返回变成它的最少相邻交换次数。

## 先求第 k 个后继排列，再统计稳定配对的逆序数

按字典序执行 k 次下一排列。依次取出目标数位在原串中尚未使用的最早位置，用树状数组扣除其前面已经移走的数位，累加还要跨过的位数。

## 为什么成立

下一排列把最靠右的可增加位置换成最小的较大值，再将尾部升序。相同数位交叉配对只会增加交换，稳定配对时每次前移正好消除对应逆序，达到必要的交换数。

## Python 3 实现

```python
class Solution:
    def getMinSwaps(self, num, k):
        a = list(num)
        n = len(a)
        for _ in range(k):
            i = n - 2
            while a[i] >= a[i + 1]:
                i -= 1
            j = n - 1
            while a[j] <= a[i]:
                j -= 1
            a[i], a[j] = a[j], a[i]
            a[i + 1 :] = reversed(a[i + 1 :])
        pos = [[] for _ in range(10)]
        for i in range(n - 1, -1, -1):
            pos[int(num[i])].append(i + 1)
        tree = [0] * (n + 1)
        ans = 0
        for c in a:
            p = pos[int(c)].pop()
            ans += p - 1
            j = p
            while j:
                ans -= tree[j]
                j -= j & -j
            while p <= n:
                tree[p] += 1
                p += p & -p
        return ans
```

时间为 O(kn+n log n)，辅助空间为 O(n)。

## 边界与验证

数位可以重复，也可以有前导零。题目保证第 k 个更大排列存在。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

# 611. 有效三角形的个数

[力扣中国站原题](https://leetcode.cn/problems/valid-triangle-number/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/valid-triangle-number/submissions/764149507/)已核对 241/241 个用例。运行时间 430 ms，击败 **80.62%**，内存 19.2 MB，击败 40.77%。 [查看同语言对比](../../官方判题.md)

统计数组中能构成非退化三角形的下标三元组。

## 固定最长边后批量计数

按边长排序，固定作为最长边的最右下标。左右两边之和足够大时，当前右边与中间所有可选左边都满足条件，一起计入。

## 为什么成立

若最短边与当前最长候选之和都不超过固定边，再减小右边也无济于事，可以丢掉该短边。两种操作各排除一个端点，每个三元组只按自己的最大下标计一次。

## Python 3 实现

```python
class Solution:
    def triangleNumber(self, nums):
        a = sorted(nums)
        total = 0
        for k in range(len(a) - 1, 1, -1):
            i, j = 0, k - 1
            c = a[k]
            while i < j:
                if a[i] + a[j] > c:
                    total += j - i
                    j -= 1
                else:
                    i += 1
        return total
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

等号对应退化三角形。边长为零或有重复长度不需要额外分类。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

# 899. 有序队列

[力扣中国站原题](https://leetcode.cn/problems/orderly-queue/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

每次从前 k 个字符里取一个放到末尾，求能得到的字典序最小字符串。

## 单位置求最小循环移位，多位置直接排序

只能选首字符时，比较两个候选轮转，首次不同后将较大一侧连同已经比较过的起点区间一起排除。若至少能选两个字符，直接将整串排序。

## 为什么成立

相同前缀长度为 d 时，较大侧起点向前跳过 d 以内的任意偏移仍会败给另一侧同样偏移后的起点，所以可以整段淘汰。可选第二位时，先把第二位移到尾部，再移动第一位并转回剩余字符，便能交换开头两项。配合轮转可交换任何相邻项。

## Python 3 实现

```python
class Solution:
    def orderlyQueue(self, s, k):
        if k > 1:
            return "".join(sorted(s))
        n = len(s)
        a = s + s
        i, j, d = 0, 1, 0
        while i < n and j < n and d < n:
            if a[i + d] == a[j + d]:
                d += 1
                continue
            if a[i + d] > a[j + d]:
                i += d + 1
                if i <= j:
                    i = j + 1
            else:
                j += d + 1
                if j <= i:
                    j = i + 1
            d = 0
        start = min(i, j)
        return a[start : start + n]
```

时间为 k 为一时 O(n)，否则 O(n log n)，辅助空间为 O(n)。

## 边界与验证

重复串可能存在多个相同的最小轮转，比较满一整圈就停止。

本地通过 2 组公开输入和 206 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串 · 排序 · 最小表示法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

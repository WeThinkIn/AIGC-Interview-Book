# 2573. 找出对应 LCP 矩阵的字符串

[力扣中国站原题](https://leetcode.cn/problems/find-the-string-with-lcp/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

由所有后缀两两之间的最长公共前缀长度，还原字典序最小的小写串。

## 按首次出现分配字母，再核对所有后缀递推

正前缀长度说明首字符相同。依次给未分配的位置及其同类分配最小未用字母。按相同字符递增、不同字符为零的规则回查每个矩阵元素。

## 为什么成立

合法矩阵会唯一确定字符的等价类，按首次出现顺序赋值最小。若回查通过，从字符串末端沿每条对角线反推可知每个值都是真实公共前缀长度。

## Python 3 实现

```python
class Solution:
    def findTheString(self, lcp):
        n = len(lcp)
        a = [0] * n
        label = 0
        for i, row in enumerate(lcp):
            if a[i]:
                continue
            label += 1
            if label > 26:
                return ""
            for j in range(i, n):
                if row[j]:
                    a[j] = label
            if not a[i]:
                return ""
        for i, row in enumerate(lcp):
            nxt = lcp[i + 1] if i + 1 < n else None
            for j, v in enumerate(row):
                if a[i] != a[j]:
                    if v:
                        return ""
                elif v != 1 + (nxt[j + 1] if nxt is not None and j + 1 < n else 0):
                    return ""
        return "".join(chr(96 + x) for x in a)
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

超过二十六类、对角线错误、矩阵不对称或前缀长度矛盾都会导致空串。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 并查集 · 数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

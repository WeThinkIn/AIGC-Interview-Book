# 927. 三等分

[力扣中国站原题](https://leetcode.cn/problems/three-equal-parts/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

将二进制数组分为三个非空连续片段，使三段表示同一数值，允许前导零。

## 按一的数量对齐三段有效二进制位

先把一的数量等分，找出三段各自的首个一。第三段从这里到末尾的长度决定前两段必须保留的有效长度。

## 为什么成立

非零的相等二进制数去掉前导零后逐位相同。三个起点由一的个数唯一确定，检查长度不重叠且内容一致即可。

## Python 3 实现

```python
class Solution:
    def threeEqualParts(self, arr):
        ones = sum(arr)
        if not ones:
            return [0, 2]
        q, rem = divmod(ones, 3)
        if rem:
            return [-1, -1]
        seen = 0
        for i, x in enumerate(arr):
            if x:
                if seen == 0:
                    a = i
                if seen == q:
                    b = i
                if seen == 2 * q:
                    c = i
                    break
                seen += 1
        n = len(arr)
        width = n - c
        if a + width > b or b + width > c:
            return [-1, -1]
        while c < n:
            if arr[a] != arr[b] or arr[b] != arr[c]:
                return [-1, -1]
            a += 1
            b += 1
            c += 1
        return [a - 1, b]
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

全零时任意合法切分都可以。输出第一个片段的结束下标和第三个片段的开始下标。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

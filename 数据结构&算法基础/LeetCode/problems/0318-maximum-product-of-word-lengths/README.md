# 318. 最大单词长度乘积

[力扣中国站原题](https://leetcode.cn/problems/maximum-product-of-word-lengths/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/maximum-product-of-word-lengths/submissions/764040562/)已核对 168/168 个用例。运行时间 56 ms，击败 **99.24%**，内存 21.9 MB，击败 90.84%。 [查看同语言对比](../../官方判题.md)

在一组小写单词中选两个没有共同字母的单词，使长度乘积最大。

## 压缩字母集合，按长度上界提前结束

用二十六位掩码表示每个单词用到的字母。相同掩码只保留最长单词，按长度递减枚举两个掩码，按位与为零时更新答案。

## 为什么成立

同掩码单词拥有完全相同的可配对对象，较短者不会更好。长度已经降序，给定第一个掩码时首个不相交对象就是可选的最长搭档。L 为字符总数，d 为不同掩码数。

## Python 3 实现

```python
class Solution:
    def maxProduct(self, words):
        sizes = {}
        for word in words:
            bits = 0
            for ch in set(word):
                bits |= 1 << (ord(ch) - 97)
            if len(word) > sizes.get(bits, 0):
                sizes[bits] = len(word)
        items = sorted(((v, k) for k, v in sizes.items()), reverse=True)
        best = 0
        for i, (length, x) in enumerate(items):
            if length * length <= best:
                break
            for j in range(i + 1, len(items)):
                width, y = items[j]
                if length * width <= best:
                    break
                if not x & y:
                    best = length * width
                    break
        return best
```

时间为 O(L+d²)，辅助空间为 O(d)。

## 边界与验证

长度乘积已经不超过当前答案时，可以跳过后面的更短搭档。单词内部字母重复不会增加掩码的置位数量。

本地通过 3 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

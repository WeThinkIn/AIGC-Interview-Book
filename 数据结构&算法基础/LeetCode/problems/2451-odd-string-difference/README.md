# 2451. 差值数组不同的字符串

[力扣中国站原题](https://leetcode.cn/problems/odd-string-difference/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

除一个单词外，所有单词的相邻字母差值序列相同，找出唯一不同的单词。

## 用相对首字母的偏移量识别唯一异类

把每个字符与本词首字母的编码差作为签名。若前两个签名不同，就用第三个判断谁属于多数，否则按已经确定的共同签名找唯一例外。

## 为什么成立

相对首字符的偏移量是相邻差值的前缀和，差分又能从偏移量还原相邻差值。因此比较两种签名完全等价。题目保证只有一个例外，前三项足以确定共同签名。

## Python 3 实现

```python
class Solution:
    def oddString(self, words):
        def signature(w):
            return tuple(ord(c) - ord(w[0]) for c in w)

        a, b = map(signature, words[:2])
        if a != b:
            return words[1] if signature(words[2]) == a else words[0]
        for i in range(2, len(words)):
            w = words[i]
            if signature(w) != a:
                return w
```

时间为 O(nL)，L 为单词长，辅助空间为 O(L)。

## 边界与验证

字母差值按普通整数计算，不能对二十六取模。至少有三个单词，可以安全使用第三个判别。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

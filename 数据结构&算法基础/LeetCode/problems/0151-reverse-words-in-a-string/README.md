# 151. 反转字符串中的单词

[力扣中国站原题](https://leetcode.cn/problems/reverse-words-in-a-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/reverse-words-in-a-string/submissions/764038490/)已核对 62/62 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 41.75%。 [查看同语言对比](../../官方判题.md)

把句子中的单词次序反转，清除多余空格并保留单词内部的字符顺序。

## 先切分有效单词，再逆序连接

不传分隔符调用 split，自动略去连续空白和首尾空白。逆序遍历切分后的单词，用单个空格连接。

## 为什么成立

每个非空词段在切分后恰好出现一次。对词段列表倒序不会改变单词内部的拼写，统一连接后词间恰有一个空格。

## Python 3 实现

```python
class Solution:
    def reverseWords(self, message):
        return " ".join(reversed(message.split()))
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

全空格输入得到空字符串。指定单个空格作为 split 参数会产生额外空项。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

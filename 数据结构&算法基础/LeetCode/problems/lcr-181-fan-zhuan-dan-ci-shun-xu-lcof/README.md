# LCR 181. 字符串中的单词反转

[力扣中国站原题](https://leetcode.cn/problems/fan-zhuan-dan-ci-shun-xu-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

把句子中的单词次序反转，清除多余空格并保留单词内部的字符顺序。

## 先切分有效单词，再逆序连接

不传分隔符调用 split，自动略去连续空白和首尾空白。逆序遍历切分后的单词，用单个空格连接。

## 为什么成立

每个非空词段在切分后恰好出现一次。对词段列表倒序不会改变单词内部的拼写，统一连接后词间恰有一个空格。

## Python 3 实现

```python
class Solution:
    def reverseMessage(self, message):
        return " ".join(reversed(message.split()))
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

全空格输入得到空字符串。指定单个空格作为 split 参数会产生额外空项。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

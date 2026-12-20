# 2325. 解密消息

[力扣中国站原题](https://leetcode.cn/problems/decode-the-message/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

密钥中每种字母首次出现的次序对应字母表顺序，按此规则还原给定消息。

## 按首次出现顺序生成字母转换表

去掉密钥空格后，用保持插入次序的字典去重。将得到的字符序列依次映射到标准小写字母表，对整条消息做字符转换。

## 为什么成立

已有键再次出现不会改变它在字典中的位置，故提取出的顺序就是每个字母第一次出现的顺序。按位置生成的一一映射完全符合解码规则。

## Python 3 实现

```python
class Solution:
    def decodeMessage(self, key, message):
        letters = "".join(dict.fromkeys(key.replace(" ", "")))
        return message.translate(str.maketrans(letters, "abcdefghijklmnopqrstuvwxyz"))
```

时间为 O(n + m)，辅助空间为 O(n)，含去空格的临时字符串。

## 边界与验证

题目保证密钥含全部二十六种字母。空格不参与建表，消息中的空格会原样保留。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

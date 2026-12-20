# 1832. 判断句子是否为全字母句

[力扣中国站原题](https://leetcode.cn/problems/check-if-the-sentence-is-pangram/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

判断句子是否包含所有小写英文字母。

## 检查不同小写字母的数量

将字符串中的字母去重后，检查集合大小是否恰好为二十六。

## 为什么成立

输入只含小写英文字母，所有可能字符组成的全集有二十六个元素。子集与全集大小相等就表示包含全部字母。

## Python 3 实现

```python
class Solution:
    def checkIfPangram(self, sentence):
        return len(set(sentence)) == 26
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

重复字母不增加种类数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

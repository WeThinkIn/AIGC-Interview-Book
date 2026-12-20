# 2490. 回环句

[力扣中国站原题](https://leetcode.cn/problems/circular-sentence/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

判断相邻词之间以及最后与第一个词之间，前词尾字母和后词首字母是否始终相同。

## 在每个空格两侧直接核对首尾字母

先检查整句的第一个和最后一个字母，再遍历每个空格，比较它前后紧挨的两个字符。

## 为什么成立

每个内部词边界恰好对应一个空格，其左右邻居分别是前词的结尾和后词的开头。首尾边界另外比较一次，就覆盖了环上所有相邻关系。

## Python 3 实现

```python
class Solution:
    def isCircularSentence(self, sentence):
        if sentence[0] != sentence[-1]:
            return False
        return all(
            sentence[i - 1] == sentence[i + 1]
            for i, c in enumerate(sentence)
            if c == " "
        )
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

句子无前后空格且词间只有一个空格。单个词只需检查自身的首尾字母，大小写必须相同。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

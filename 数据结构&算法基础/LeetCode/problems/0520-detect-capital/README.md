# 520. 检测大写字母

[力扣中国站原题](https://leetcode.cn/problems/detect-capital/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/detect-capital/submissions/764053498/)已核对 553/553 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 12.15%。 [查看同语言对比](../../官方判题.md)

判断英文单词是否全大写、全小写或仅首字母大写。

## 用字符串大小写谓词判定

依次检查整串大写、整串小写与首字母大写的单词格式，任一满足就返回真。

## 为什么成立

输入仅有英文字母，标题格式只有一个词，恰好要求首字母大写且其余字母小写。三项覆盖所有允许的情况。

## Python 3 实现

```python
class Solution:
    def detectCapitalUse(self, word):
        return word.isupper() or word.islower() or word.istitle()
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

输入保证没有标点或空格。若扩展到多个单词，标题格式的含义也会改变。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

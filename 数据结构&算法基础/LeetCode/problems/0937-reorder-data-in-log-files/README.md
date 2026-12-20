# 937. 重新排列日志文件

[力扣中国站原题](https://leetcode.cn/problems/reorder-data-in-log-files/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

把字母日志移到数字日志之前，字母日志按内容再按标识符排序，数字日志维持输入次序。

## 利用稳定排序保留数字日志的原顺序

第一次空格前是标识符，其余部分作为内容。字母日志使用类别、内容和标识符三个排序字段，数字日志都使用相同的类别键。

## 为什么成立

类别先分出两组，字母组内比较顺序与要求一致。Python 的稳定排序会保持所有相同键的相对顺序，数字日志因而不会重排。w 表示最大日志长度。

## Python 3 实现

```python
class Solution:
    def reorderLogFiles(self, logs):
        def key(line):
            name, text = line.split(" ", 1)
            return (1,) if text[0].isdigit() else (0, text, name)

        return sorted(logs, key=key)
```

时间为 O(n·w log n)，辅助空间为 O(nw)。

## 边界与验证

分类依据是正文首字符。标识符本身可以含有数字，不能拿整行首字符判断类型。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)

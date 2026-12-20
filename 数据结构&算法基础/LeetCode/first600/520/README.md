# 520. 检测大写字母

简单 · 算法 · [原题](https://leetcode.cn/problems/detect-capital/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../519/README.md) · [下一题](../521/README.md)

判断英文单词是否全大写、全小写或仅首字母大写。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/detect-capital/submissions/764053498/) | 553/553 | 0 ms | 100.00% | 19.2 MB | 12.15% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用字符串大小写谓词判定

依次检查整串大写、整串小写与首字母大写的单词格式，任一满足就返回真。

### 为什么成立

输入仅有英文字母，标题格式只有一个词，恰好要求首字母大写且其余字母小写。三项覆盖所有允许的情况。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

输入保证没有标点或空格。若扩展到多个单词，标题格式的含义也会改变。

### Python 3

```python
class Solution:
    def detectCapitalUse(self, word):
        return word.isupper() or word.islower() or word.istitle()
```

## C++ 与 Java 的实现细节

统计大写字母个数。全小写、全大写或仅首字母大写恰好覆盖三种合法形式。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool detectCapitalUse(string word) {
        int upper = 0;
        for (char c : word)
            if (c <= 'Z') upper++;
        return upper == 0 || upper == word.size() || (upper == 1 && word[0] <= 'Z');
    }
};
```

### Java

```java
class Solution {
    public boolean detectCapitalUse(String word) {
        int upper = 0;
        for (int i = 0; i < word.length(); i++)
            if (word.charAt(i) <= 'Z') upper++;
        return upper == 0 || upper == word.length() || (upper == 1 && word.charAt(0) <= 'Z');
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

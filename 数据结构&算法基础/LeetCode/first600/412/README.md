# 412. Fizz Buzz

简单 · 算法 · [原题](https://leetcode.cn/problems/fizz-buzz/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../411/README.md) · [下一题](../413/README.md)

依次输出从一到 n 的字符串，按是否被三和五整除替换为相应单词。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/fizz-buzz/submissions/764048419/) | 8/8 | 1 ms | 41.21% | 19.3 MB | 68.12% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/fizz-buzz/submissions/764159839/) | 8/8 | 1 ms | 41.86% | 19.4 MB | 52.40% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按两个整除条件独立追加单词

对每个数字分别检查两个整除条件，按规定次序追加 Fizz 和 Buzz，若没有追加则转为十进制字符串。

### 为什么成立

每个条件独立决定一个单词是否出现，两者同时成立时自然得到拼接结果，四种情况互相完备。

时间复杂度为 `O(n)，按题设定宽整数计`，辅助空间为 `O(1)，不计输出`。

### 边界条件

两个判断都要执行。使用互斥分支会漏掉十五的倍数。

### Python 3 · 基础解

```python
class Solution:
    def fizzBuzz(self, n):
        out = []
        for i in range(1, n + 1):
            name = ""
            if i % 3 == 0:
                name = "Fizz"
            if i % 5 == 0:
                name += "Buzz"
            out.append(name or str(i))
        return out
```

## 用十五项周期表分派输出

预先按模十五的余数记录应该输出的单词，空位则转成当前数字。

三和五的最小公倍数是十五，每十五个数的两种整除关系完全重复。一个周期即可决定所有替换。

时间为 O(n) 次查表，另计数字转字符串开销，辅助空间为 O(1)，不计返回值。余数零对应同时整除三和五，输出合并后的字符串。

### Python 3 · 对照解

```python
class Solution:
    def fizzBuzz(self, n):
        pattern = (
            "FizzBuzz",
            "",
            "",
            "Fizz",
            "",
            "Buzz",
            "Fizz",
            "",
            "",
            "Fizz",
            "Buzz",
            "",
            "Fizz",
            "",
            "",
        )
        return [pattern[i % 15] or str(i) for i in range(1, n + 1)]
```

## C++ 与 Java 的实现细节

先判断 15 的倍数，再判断 3 或 5 的倍数，保证同时满足两个条件时输出完整字符串。按题面整数位数有界计，时间 O(n)，除结果外空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<string> fizzBuzz(int n) {
        vector<string> ans;
        ans.reserve(n);
        for (int i = 1; i <= n; i++)
            ans.push_back(i % 15 == 0  ? "FizzBuzz"
                          : i % 3 == 0 ? "Fizz"
                          : i % 5 == 0 ? "Buzz"
                                       : to_string(i));
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<String> fizzBuzz(int n) {
        List<String> ans = new ArrayList<>(n);
        for (int i = 1; i <= n; i++)
            ans.add(i % 15 == 0  ? "FizzBuzz"
                    : i % 3 == 0 ? "Fizz"
                    : i % 5 == 0 ? "Buzz"
                                 : Integer.toString(i));
        return ans;
    }
}
```

## 本地复核

基础解 通过 3 + 65 组、对照解 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

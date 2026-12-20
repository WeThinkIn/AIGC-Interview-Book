# 401. 二进制手表

简单 · 算法 · [原题](https://leetcode.cn/problems/binary-watch/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../400/README.md) · [下一题](../402/README.md)

给定点亮的指示灯总数，返回二进制手表可能显示的所有时间。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/binary-watch/submissions/764047811/) | 11/11 | 0 ms | 100.00% | 19.3 MB | 10.92% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 枚举合法时间并计算置位数

分别枚举十二种小时与六十种分钟，二进制表示中的 1 各对应一盏亮灯。筛选两部分亮灯数之和。

### 为什么成立

枚举范围恰好覆盖一天内所有不同的十二小时制显示，每个合法时间只对应一种二进制表示。

时间复杂度为 `O(1)，共 720 个候选`，辅助空间为 `O(1)，不计输出`。

### 边界条件

分钟须补足两位，小时不补零。灯数太多时结果为空。

### Python 3

```python
class Solution:
    def readBinaryWatch(self, turnedOn):
        return [
            f"{h}:{m:02d}"
            for h in range(12)
            for m in range(60)
            if h.bit_count() + m.bit_count() == turnedOn
        ]
```

## C++ 与 Java 的实现细节

只枚举合法小时与分钟，把两者的二进制置位数相加。分钟补足两位。共检查 720 个时间点，除输出外时间和空间有固定上限。

### C++

```cpp
class Solution {
public:
    vector<string> readBinaryWatch(int turnedOn) {
        vector<string> ans;
        for (int h = 0; h < 12; h++)
            for (int m = 0; m < 60; m++)
                if (__builtin_popcount(h) + __builtin_popcount(m) == turnedOn)
                    ans.push_back(to_string(h) + (m < 10 ? ":0" : ":") + to_string(m));
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<String> readBinaryWatch(int turnedOn) {
        List<String> ans = new ArrayList<>();
        for (int h = 0; h < 12; h++)
            for (int m = 0; m < 60; m++)
                if (Integer.bitCount(h) + Integer.bitCount(m) == turnedOn)
                    ans.add(h + (m < 10 ? ":0" : ":") + m);
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 11 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

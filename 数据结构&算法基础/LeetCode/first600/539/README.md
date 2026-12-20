# 539. 最小时间差

中等 · 算法 · [原题](https://leetcode.cn/problems/minimum-time-difference/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../538/README.md) · [下一题](../540/README.md)

求二十四小时钟面上任意两个时刻之间最短的分钟距离。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/minimum-time-difference/submissions/764054262/) | 116/116 | 0 ms | 100.00% | 20.6 MB | 98.78% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 把时间排序后补上跨午夜的一段

统一换算成自零点起的分钟数，排序后比较相邻差，额外比较末时刻到次日首时刻的距离。

### 为什么成立

圆环上任意一条包含其他时刻的弧都能分成更短的相邻间隔，故最小值必在相邻时刻之间。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

一天只有 1440 个不同的分钟点，输入更多时一定存在重复，可直接返回零。

### Python 3

```python
class Solution:
    def findMinDifference(self, timePoints):
        if len(timePoints) > 1440:
            return 0
        minutes = sorted(int(x[:2]) * 60 + int(x[3:]) for x in timePoints)
        best = 1440 + minutes[0] - minutes[-1]
        for i in range(1, len(minutes)):
            delta = minutes[i] - minutes[i - 1]
            if delta < best:
                best = delta
        return best
```

## C++ 与 Java 的实现细节

一天只有 1440 分钟，输入数更多就必有重复。用布尔数组记下出现时间，扫描相邻差值时再补上跨越午夜的一对。时间 O(n+1440)，额外空间 O(1440)。

### C++

```cpp
class Solution {
public:
    int findMinDifference(vector<string>& timePoints) {
        if (timePoints.size() > 1440) return 0;
        bool seen[1440] = {};
        for (auto& s : timePoints) {
            int t = ((s[0] - '0') * 10 + s[1] - '0') * 60 + (s[3] - '0') * 10 + s[4] - '0';
            if (seen[t]) return 0;
            seen[t] = true;
        }
        int first = -1, prev = -1, best = 1440;
        for (int t = 0; t < 1440; t++)
            if (seen[t]) {
                if (prev < 0)
                    first = t;
                else
                    best = min(best, t - prev);
                prev = t;
            }
        return min(best, first + 1440 - prev);
    }
};
```

### Java

```java
class Solution {
    public int findMinDifference(List<String> timePoints) {
        if (timePoints.size() > 1440) return 0;
        boolean[] seen = new boolean[1440];
        for (String s : timePoints) {
            int t = ((s.charAt(0) - '0') * 10 + s.charAt(1) - '0') * 60 + (s.charAt(3) - '0') * 10
                + s.charAt(4) - '0';
            if (seen[t]) return 0;
            seen[t] = true;
        }
        int first = -1, prev = -1, best = 1440;
        for (int t = 0; t < 1440; t++)
            if (seen[t]) {
                if (prev < 0)
                    first = t;
                else
                    best = Math.min(best, t - prev);
                prev = t;
            }
        return Math.min(best, first + 1440 - prev);
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

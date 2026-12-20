# 252. 会议室

简单 · 算法 · [原题](https://leetcode.cn/problems/meeting-rooms/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../251/README.md) · [下一题](../253/README.md)

判断一个人能否参加给出的所有会议。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0252.Meeting%20Rooms/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按开始时间比较相邻会议

按开始时间排序，依次检查后一场的开始时刻是否早于前一场的结束。

### 为什么成立

若所有相邻对都不重叠，先前的会议都能在下一场之前结束。若存在冲突，最早发生冲突的位置一定能通过相邻比较发现。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)，来自排序`。

### 边界条件

前一场结束时可以立即参加下一场。没有会议时也能全部参加。

### Python 3

```python
class Solution:
    def canAttendMeetings(self, intervals):
        intervals.sort()
        return all(
            intervals[i][0] >= intervals[i - 1][1] for i in range(1, len(intervals))
        )
```

## C++ 与 Java 的实现细节

按开始时间排序后，相邻会议只要有一次严格重叠就不能全部出席。前一场结束与后一场开始相同是允许的。时间 O(n log n)，会重排输入，额外空间取决于排序实现。

### C++

```cpp
class Solution {
public:
    bool canAttendMeetings(vector<vector<int>>& intervals) {
        sort(intervals.begin(), intervals.end());
        for (int i = 1; i < intervals.size(); i++)
            if (intervals[i][0] < intervals[i - 1][1]) return false;
        return true;
    }
};
```

### Java

```java
class Solution {
    public boolean canAttendMeetings(int[][] intervals) {
        Arrays.sort(intervals, (a, b) -> Integer.compare(a[0], b[0]));
        for (int i = 1; i < intervals.length; i++)
            if (intervals[i][0] < intervals[i - 1][1]) return false;
        return true;
    }
}
```

## 本地复核

Python 3 通过 200 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)

# 253. 会议室 II

中等 · 算法 · [原题](https://leetcode.cn/problems/meeting-rooms-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../252/README.md) · [下一题](../254/README.md)

求能安排全部会议所需的最少会议室数。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0253.Meeting%20Rooms%20II/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 用两个有序时间流复用最早空出的会议室

分别排序开始和结束时刻。新会议到来时若已有尚未被复用的结束时刻，就消耗最早的一个，否则新增一间房。

### 为什么成立

每个结束时刻至多供一个新会议接替。没有可用结束时刻时所有现有房间都被占用，新增房间不可避免。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

同一时刻先结束再开始可以共用一间。空列表不进入循环。

### Python 3

```python
class Solution:
    def minMeetingRooms(self, intervals):
        start = sorted(x for x, y in intervals)
        end = sorted(y for x, y in intervals)
        rooms = done = 0
        for x in start:
            if x >= end[done]:
                done += 1
            else:
                rooms += 1
        return rooms
```

## C++ 与 Java 的实现细节

分别排序所有开始和结束时刻。新会议可以接替最早结束的会议时，消费一次空闲记录，否则必须增加房间。时间 O(n log n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int minMeetingRooms(vector<vector<int>>& intervals) {
        vector<int> starts, ends;
        for (auto& v : intervals) {
            starts.push_back(v[0]);
            ends.push_back(v[1]);
        }
        sort(starts.begin(), starts.end());
        sort(ends.begin(), ends.end());
        int used = 0, free = 0;
        for (int x : starts)
            if (x >= ends[free])
                free++;
            else
                used++;
        return used;
    }
};
```

### Java

```java
class Solution {
    public int minMeetingRooms(int[][] intervals) {
        int n = intervals.length;
        int[] starts = new int[n], ends = new int[n];
        for (int i = 0; i < n; i++) {
            starts[i] = intervals[i][0];
            ends[i] = intervals[i][1];
        }
        Arrays.sort(starts);
        Arrays.sort(ends);
        int used = 0, free = 0;
        for (int x : starts)
            if (x >= ends[free])
                free++;
            else
                used++;
        return used;
    }
}
```

## 本地复核

Python 3 通过 200 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)

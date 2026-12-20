SELECT question_id AS survey_log
FROM SurveyLog
GROUP BY question_id
HAVING COUNT(*) FILTER (WHERE action = 'show') > 0
ORDER BY (COUNT(*) FILTER (WHERE action = 'answer'))::numeric
       / (COUNT(*) FILTER (WHERE action = 'show')) DESC,
         question_id
LIMIT 1;

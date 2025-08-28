// ProctoringClient.js
import React, { useEffect, useState } from 'react';
import { View, Text, Button } from 'react-native';
import io from 'socket.io-client';

const ProctoringClient = () => {
  const [socket, setSocket] = useState(null);
  const [alerts, setAlerts] = useState([]);
  
  useEffect(() => {
    const newSocket = io('http://localhost:8080');
    setSocket(newSocket);
    
    newSocket.on('new_alert', (alertData) => {
      setAlerts(prev => [...prev, alertData]);
    });
    
    return () => newSocket.close();
  }, []);
  
  const startMonitoring = () => {
    socket.emit('start_monitoring', { candidate_name: 'Mobile User' });
  };
  
  return (
    <View>
      <Text>Proctoring System</Text>
      <Button title="Start Monitoring" onPress={startMonitoring} />
      {alerts.map((alert, index) => (
        <Text key={index}>{alert.message}</Text>
      ))}
    </View>
  );
};